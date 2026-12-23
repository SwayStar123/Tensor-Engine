"""The engine descriptor a `torch.optim` optimizer's update is (`read_optimizer`): each stock class's step as a
composition of the calculus's transforms, read off its param groups' settings, or a refusal naming what no transform
rule expresses. A torch optimizer exposes its update only through its class (Adam and NAdam share every setting's
name), so each class maps to a reader of its settings; a subclass, whose step may differ, is refused. Settings that
change only how the step is computed (``foreach``, ``fused``, ``capturable``, ``differentiable``) are not read."""
from __future__ import annotations

import torch

from .calculus import Assignment, Chain, Elementwise, Identity, MemoryClass, Momentum, Optimizer


def _coupled(transform, decay: float) -> Chain:
    """``transform``'s chain with ``decay`` added to the gradient as L2 before it (torch's ``weight_decay`` there)."""
    return Chain(transform, gradient_coupled_l2=True, coupled_decay=decay) if decay else Chain(transform)


def _plain_sgd() -> Identity:
    # no momentum buffer: no memory for a clock to scale
    return Identity(memory_class=MemoryClass.FIXED)


def _sgd(group: dict) -> Chain:
    if group["dampening"]:
        raise ValueError(f"dampening={group['dampening']}: torch.optim.SGD scales every gradient after the first by 1 - "
                         "dampening, which no `Momentum` form executes")
    form = Momentum.NESTEROV if group["nesterov"] else Momentum.HEAVY_BALL
    return _coupled(Identity(form=form) if group["momentum"] else _plain_sgd(), group["weight_decay"])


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
REFUSED = {
    torch.optim.NAdam: "its momentum runs a step-indexed schedule mu_t (momentum_decay) inside a Nesterov EMA, "
                       "corrected by the product of the mu's: the Adam family's rules read fixed betas",
    torch.optim.RAdam: "its first steps (rho_t <= 5) are un-normalised momentum steps (gradient degree 1) and later "
                       "ones rectified Adam steps (degree 0): no transform switches rule by step count",
    torch.optim.Adamax: "it divides by a decayed running max of |g|, which no `SecondMoment` estimator is",
    torch.optim.Adagrad: "it divides by the undecayed sum of g^2, so its step falls as t^-1/2: the calculus's second "
                         "moments are bias-corrected EMAs",
    torch.optim.Adadelta: "its step is sqrt(E[dx^2] + eps) / sqrt(E[g^2] + eps) g, sized by eps and its own past "
                          "steps: no transform is lr times a map of the gradient history alone",
    torch.optim.RMSprop: "its second moment is not bias-corrected (its first steps are 1/sqrt(1 - alpha^t) larger), "
                         "its momentum filters the normalised step and centered=True subtracts the mean's square: no "
                         "`Elementwise` variant executes it",
    torch.optim.Rprop: "its per-entry step sizes are state multiplied by etas on sign agreement and bounded in absolute "
                       "units (step_sizes): the step is not lr times a map of the gradient history",
    torch.optim.SparseAdam: "its moments decay only on rows the step's sparse gradient holds, so each row's memory "
                            "runs on its own clock: no transform rule",
    torch.optim.LBFGS: "it is a quasi-Newton method with line search over all parameters at once (a closure, curvature "
                       "pairs): not a per-parameter first-order transform",
    torch.optim.Muon: "its Newton-Schulz divides by max(||M||_F, eps) in bfloat16, which no `newton_schulz."
                      "Orthogonaliser` declares (the shipped quintic divides by ||M||_F + eps in float32), and its "
                      "default adjust_lr_fn scales lr by sqrt(max(1, rows / cols)), a shape factor no transform rule "
                      "declares",
    torch.optim.Adafactor: "its beta2_t = 1 - t^beta2_decay is a step-indexed schedule and its lr is relative to "
                           "max(eps2, RMS(theta)): the calculus's Adafactor (`update_norms.ADAFACTOR`) runs a fixed "
                           "beta2 and an absolute lr",
}


def read_optimizer(optimizer: torch.optim.Optimizer, model: torch.nn.Module | None = None) -> Optimizer:
    """The engine descriptor executing ``optimizer``'s update (for `derive_for`, `parameterize`), its base settings
    (lr, betas, eps, decay) being the user's constants. Groups reading different descriptors (L2 on some groups only)
    need ``model``, whose parameter names (the trace's) key an `Assignment`. Raises ValueError naming why a class or a
    setting is refused."""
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
    if all(d == descriptors[0] for d in descriptors):
        return descriptors[0]
    if model is None:
        raise ValueError(f"{name}: its groups read different descriptors ({', '.join(d.name for d in descriptors)}): "
                         "pass model= to key them by parameter name")
    names = {id(p): n for n, p in model.named_parameters(remove_duplicate=False)}
    rules = []
    for group, descriptor in zip(optimizer.param_groups, descriptors):
        if any(id(p) not in names for p in group["params"]):
            raise ValueError(f"{name}: a parameter of its groups is not one of model's")
        held = frozenset(names[id(p)] for p in group["params"])
        rules.append((lambda param, geometry, held=held: param.name in held, descriptor, None))
    return Assignment(rules, f"{kind.__name__.lower()} groups")
