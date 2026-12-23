"""The engine descriptor a `torch.optim` optimizer's update is (`read_optimizer`): each stock class's step as a
composition of the calculus's transforms, read off its param groups' settings, or a refusal naming what no transform
rule expresses. A torch optimizer exposes its update only through its class (Adam and NAdam share every setting's
name), so each class maps to a reader of its settings; a subclass, whose step may differ, is refused. Settings that
change only how the step is computed (``foreach``, ``fused``, ``capturable``, ``differentiable``) are not read."""
from __future__ import annotations

import torch

from .calculus import Assignment, Chain, Elementwise, Identity, MemoryClass, Momentum, Optimizer, SecondMoment
from .frontend import Traced
from .update_norms import PostSecondMoment

# a group's base values, which `param_groups` takes once for every group
BASE_SETTINGS = ("lr", "betas", "eps", "momentum", "weight_decay")


def _coupled(transform, decay: float) -> Chain:
    """``transform``'s chain with ``decay`` added to the gradient as L2 before it (torch's ``weight_decay`` there)."""
    return Chain(transform, gradient_coupled_l2=True, coupled_decay=decay) if decay else Chain(transform)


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
    step = Elementwise(amsgrad=group["amsgrad"])
    return Chain(step) if group["decoupled_weight_decay"] else _coupled(step, group["weight_decay"])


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


READERS = {torch.optim.SGD: _sgd, torch.optim.Adam: _adam, torch.optim.AdamW: _adam, torch.optim.ASGD: _asgd,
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


def _base_value(value):
    return tuple(map(float, value)) if isinstance(value, (tuple, list)) else float(value)


def read_optimizer(optimizer: torch.optim.Optimizer, traced: Traced, model: torch.nn.Module) -> Optimizer:
    """The engine descriptor executing ``optimizer``'s update on ``model``, the module ``traced`` traced (for
    `derive_for`, `parameterize`). Its base values (lr, betas or momentum as beta1, eps, decay) are the user's constants,
    one of each for every group. Groups reading different descriptors (Nesterov on some) give an `Assignment` by the
    trace's engine names. Raises ValueError naming why a class or a setting is refused, or a parameter the trace trains
    and ``optimizer`` does not."""
    kind = type(optimizer)
    name = f"torch.optim.{kind.__name__}"
    if kind in REFUSED:
        raise ValueError(f"{name}: {REFUSED[kind]}")
    if kind not in READERS:
        raise ValueError(f"{kind.__qualname__}: not a stock torch.optim class the engine reads (a subclass's step may "
                         f"differ from its base's; read: {sorted(c.__name__ for c in READERS)})")
    descriptors = []
    for index, group in enumerate(optimizer.param_groups):
        if group["maximize"]:
            raise ValueError(f"{name} group {index}: maximize=True ascends the traced loss, which the derivation "
                             "descends: trace the negated objective")
        try:
            descriptors.append(READERS[kind](group))
        except ValueError as refusal:
            raise ValueError(f"{name} group {index}: {refusal}") from None
    for setting in BASE_SETTINGS:
        # a group without momentum reads no beta1, so it may sit beside one with
        values = {_base_value(g[setting]) for g in optimizer.param_groups
                  if setting in g and (setting != "momentum" or g[setting])}
        if len(values) > 1:
            raise ValueError(f"{name}: its groups differ in {setting} ({sorted(values)}): the rules scale one base value "
                             "(`param_groups` takes a single base_lr, base_betas, base_eps and base_weight_decay)")
    read = {id(p): descriptor for group, descriptor in zip(optimizer.param_groups, descriptors) for p in group["params"]}
    named = list(model.named_parameters(remove_duplicate=False))
    if not read.keys() <= {id(p) for _, p in named}:
        raise ValueError(f"{name}: a parameter of its groups is not one of model's")
    held: dict[str, Optimizer] = {}
    for torch_name, p in named:
        engine = traced.engine_name(torch_name)
        param = traced.graph.params.get(engine)
        if param is None or not param.trainable:
            continue
        if id(p) not in read or not p.requires_grad:
            raise ValueError(f"{name}: {torch_name} is trained in the trace but not by this optimizer "
                             f"({'requires_grad=False' if id(p) in read else 'in no group'}): add it, or trace it with "
                             "requires_grad=False")
        if held.setdefault(engine, read[id(p)]) != read[id(p)]:
            raise ValueError(f"{name}: {torch_name} reads {read[id(p)].name} where another parameter the engine derives "
                             f"as {engine} (a stacked block, a tied weight) reads {held[engine].name}")
    if all(d == descriptors[0] for d in descriptors):
        return descriptors[0]
    rules = []
    for descriptor in dict.fromkeys(held.values()):
        names = frozenset(engine for engine, own in held.items() if own == descriptor)
        rules.append((lambda param, geometry, names=names: param.name in names, descriptor, None))
    rules.append((lambda param, geometry: not param.trainable, descriptors[0], None))     # frozen: takes no step
    return Assignment(rules, f"{kind.__name__.lower()} groups")
