"""The engine descriptor a `torch.optim` optimizer's update is (`read_optimizer`): each stock class's step as a
composition of the calculus's transforms, read off its param groups' settings, or a refusal naming what no transform
rule expresses. A torch optimizer exposes its update only through its class (Adam and NAdam share every setting's
name), so each class maps to a reader of its settings; a subclass, whose step may differ, is refused. Settings that
change only how the step is computed (``foreach``, ``fused``, ``capturable``, ``differentiable``) are not read."""
from __future__ import annotations

import torch

from .calculus import Assignment, Chain, Elementwise, Identity, MemoryClass, Momentum, Optimizer
from .frontend import Traced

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
    if group["amsgrad"]:
        raise ValueError("amsgrad=True divides by the running max of V, which no `SecondMoment` estimator is (the "
                         "calculus's second moments are EMAs)")
    return Chain(Elementwise()) if group["decoupled_weight_decay"] else _coupled(Elementwise(), group["weight_decay"])


def _asgd(group: dict) -> Chain:
    if group["lambd"]:
        raise ValueError(f"lambd={group['lambd']}: torch.optim.ASGD steps by lr / (1 + lambd lr t)^alpha, a "
                         "step-indexed schedule, and decays theta (1 - lambd eta_t) beside its L2: no transform rule "
                         "(lambd=0 is plain SGD)")
    return _coupled(_plain_sgd(), group["weight_decay"])     # its average ax is not read by the step


READERS = {torch.optim.SGD: _sgd, torch.optim.Adam: _adam, torch.optim.AdamW: _adam, torch.optim.ASGD: _asgd}
_REFUSALS = {
    "NAdam": "its momentum runs a step-indexed schedule mu_t (momentum_decay) inside a Nesterov EMA, "
        "corrected by the product of the mu's: the Adam family's rules read fixed betas",
    "RAdam": "its first steps (rho_t <= 5) are un-normalised momentum steps (gradient degree 1) and later "
        "ones rectified Adam steps (degree 0): no transform switches rule by step count",
    "Adamax": "it divides by a decayed running max of |g|, which no `SecondMoment` estimator is",
    "Adagrad": "it divides by the undecayed sum of g^2, so its step falls as t^-1/2: the calculus's second "
        "moments are bias-corrected EMAs",
    "Adadelta": "its step is sqrt(E[dx^2] + eps) / sqrt(E[g^2] + eps) g, sized by eps and its own past "
        "steps: no transform is lr times a map of the gradient history alone",
    "RMSprop": "its second moment is not bias-corrected (its first steps are 1/sqrt(1 - alpha^t) larger), "
        "its momentum filters the normalised step and centered=True subtracts the mean's square: no "
        "`Elementwise` variant executes it",
    "Rprop": "its per-entry step sizes are state multiplied by etas on sign agreement and bounded in absolute "
        "units (step_sizes): the step is not lr times a map of the gradient history",
    "SparseAdam": "its moments decay only on rows the step's sparse gradient holds, so each row's memory "
        "runs on its own clock: no transform rule",
    "LBFGS": "it is a quasi-Newton method with line search over all parameters at once (a closure, curvature "
        "pairs): not a per-parameter first-order transform",
    "Muon": "its Newton-Schulz divides by max(||M||_F, eps) in bfloat16, which no `newton_schulz."
        "Orthogonaliser` declares (the shipped quintic divides by ||M||_F + eps in float32), and its "
        "default adjust_lr_fn scales lr by sqrt(max(1, rows / cols)), a shape factor no transform rule "
        "declares",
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
