"""Setup's executable primitives in plain torch: `frontend.Traced` runs them on a `setup_plan.SetupPlan`, and `codegen`
copies this module's source into its generated file, so both apply one plan the same way. Imports torch only
(`tools/code_check.py`)."""
import torch


class Scale(torch.nn.Module):
    """A parameter use's multiplier, registered as a torch parametrization (the stored tensor stays the leaf)."""
    tensor_engine_setup = True      # setup's own, whichever copy of this module made it (`is_setup`)

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, parameter):
        return parameter * self.value


class FactorHook:
    """A free module's derived factor, applied to its output as a forward hook."""
    tensor_engine_setup = True

    def __init__(self, value):
        self.value = value

    def __call__(self, module, args, output):
        return output * self.value


class Applied:
    """Marks a model whose setup multipliers are applied (a forward hook that changes nothing), so a second
    `apply_multipliers` is refused even where the plan has no multiplier to register."""
    tensor_engine_setup = True

    def __call__(self, module, args, output):
        return None


def is_setup(value):
    """Whether ``value`` is a `Scale`, `FactorHook` or `Applied`, from the engine or a generated file's copy."""
    return getattr(type(value), "tensor_engine_setup", False) is True


def original_parameter_name(name):
    """A parameter's name before torch parametrization renamed it (``a.parametrizations.w.original`` -> ``a.w``)."""
    parts = name.split(".")
    if len(parts) >= 3 and parts[-1] == "original" and parts[-3] == "parametrizations":
        return ".".join(parts[:-3] + parts[-2:-1])
    return name


def parameters(model):
    """Every parameter name of ``model`` as built (tied names too, parametrized ones by their original name) -> its
    leaf, in an order parametrization does not change: modules in registration order, each module's names sorted."""
    found = {}
    for path, module in model.named_modules(remove_duplicate=False):
        if "parametrizations" in path.split("."):
            continue
        own = {name: p for name, p in module._parameters.items() if p is not None}
        if torch.nn.utils.parametrize.is_parametrized(module):
            own.update((name, steps.original) for name, steps in module.parametrizations.items())
        for name in sorted(own):
            found[f"{path}.{name}" if path else name] = own[name]
    return found


def unique(named):
    """The first name of each leaf in ``named`` (`parameters`): one entry per tensor the optimizer steps."""
    seen, out = set(), {}
    for name, p in named.items():
        if id(p) not in seen:
            seen.add(id(p))
            out[name] = p
    return out


def orthogonal_(p, std, members, rows):
    """Fill ``p`` in place: ``members`` stacked (rows x numel / (members rows)) matrices, each orthogonal at entry RMS
    ``std``, drawn at float32 or wider (torch's QR has no half-precision CPU kernel)."""
    if p.numel() % (members * rows):
        raise ValueError(f"a tensor of shape {tuple(p.shape)} is not {members} matrices of {rows} rows")
    with torch.no_grad():
        for member in p.view(members, rows, -1):
            draw = torch.empty(member.shape, dtype=torch.promote_types(p.dtype, torch.float32), device=p.device)
            member.copy_(torch.nn.init.orthogonal_(draw, gain=std * max(member.shape) ** 0.5))
    return p


def uniform_(p, std):
    """Fill ``p`` in place, entries uniform of RMS ``std``."""
    bound = 3 ** 0.5 * std
    return p.uniform_(-bound, bound)


@torch.no_grad()
def init_(model, plan):
    """Re-initialise ``model``'s parameters by ``plan``'s (name, kind, value) operations, in order (`SetupPlan.init`)."""
    params = parameters(model)
    own = {name: float(params[name].double().pow(2).mean().sqrt()) for name, kind, _ in plan if kind == "rescaled"}
    zero = [name for name, rms in own.items() if rms == 0]
    if zero:        # checked before any change, so a refusal leaves the model as it was
        raise ValueError(f"{', '.join(zero)}: base init kept and rescaled, but the module's tensor is zero")
    for name, kind, value in plan:
        p = params[name]
        if kind == "zero":
            p.zero_()
        elif kind == "const":
            p.fill_(value)
        elif kind == "rescaled":
            p.mul_(value / own[name])
        elif kind == "orthogonal":
            orthogonal_(p, *value)
        elif kind == "uniform":
            uniform_(p, value)
        else:
            p.normal_(0.0, value)


def param_groups(model, groups):
    """``groups`` (`SetupPlan.groups`: each names its parameter) with each one's tensor, for an optimizer."""
    params = parameters(model)
    return [{"params": [params[group["name"]]], **group} for group in groups]


def apply_multipliers(model, parameter_multipliers, factors):
    """Register each parameter use's multiplier (a `Scale` parametrization, by original name) and each free module's
    factor (a `FactorHook`), once: a model already set up is refused before any change. Returns the hooks' handles.

    Parametrization renames state-dict keys from ``module.weight`` to ``module.parametrizations.weight.original``;
    save and load checkpoints in the same parametrization state."""
    if any(is_setup(hook) for module in model.modules() for hook in module._forward_hooks.values()):
        raise ValueError("setup multipliers are already applied to this model; apply multipliers only once")
    modules = dict(model.named_modules(remove_duplicate=False))
    paths = {name: (name.rsplit(".", 1) if "." in name else ("", name)) for name in parameter_multipliers}
    if unknown := [name for name, (path, _) in paths.items() if path not in modules] + \
            [name for name in factors if name not in modules]:
        raise ValueError(f"multipliers name no module of the model: {unknown}")
    registrations = []
    for name, (path, attribute) in paths.items():
        if torch.nn.utils.parametrize.is_parametrized(modules[path], attribute):
            raise ValueError(f"{name}: a parametrization is already registered; set up a freshly built model")
        registrations.append((modules[path], attribute, parameter_multipliers[name]))
    hooked = [(modules[name], value) for name, value in factors.items()]
    for module, attribute, value in registrations:
        torch.nn.utils.parametrize.register_parametrization(module, attribute, Scale(value))
    model.register_forward_hook(Applied())
    return [module.register_forward_hook(FactorHook(value)) for module, value in hooked]
