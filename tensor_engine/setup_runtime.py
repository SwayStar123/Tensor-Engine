"""Setup's executable primitives in plain torch: `frontend.Traced` runs them on a `setup_plan.SetupPlan`, and `codegen`
copies this module's source into its generated file, so both apply one plan the same way. Imports torch only
(`tools/code_check.py`)."""
import torch


class Scale(torch.nn.Module):
    """A parameter use's multiplier, registered as a torch parametrization (the stored tensor stays the leaf);
    ``position``: the parameter's place among its module's own before it was parametrized (`parameters`)."""
    tensor_engine_setup = True      # setup's own, whichever copy of this module made it (`is_setup`)

    def __init__(self, value, position):
        super().__init__()
        self.value, self.position = value, position

    def forward(self, parameter):
        return parameter * self.value


class FactorHook:
    """A free module's derived factor, applied to its output as a forward hook."""
    tensor_engine_setup = True

    def __init__(self, value):
        self.value = value

    def __call__(self, module, args, output):
        return output * self.value


class GuardedForward:
    """Check the shape-dependent coefficients' input extents before entering the module's forward."""
    tensor_engine_setup = True

    def __init__(self, model, input_guards):
        self.__wrapped__ = model.forward
        self.instance_forward = "forward" in vars(model)
        self.input_guards = input_guards

    def __call__(self, *args, **kwargs):
        for i, name, rank, axis, expected in self.input_guards:
            value = args[i] if i < len(args) else kwargs.get(name)
            if not isinstance(value, torch.Tensor) or value.ndim != rank:
                raise ValueError(f"{name}: shape-dependent scaling requires a rank-{rank} tensor")
            if value.shape[axis] != expected:
                raise ValueError(f"{name}: axis {axis} has extent {value.shape[axis]}, expected {expected}")
        return self.__wrapped__(*args, **kwargs)


def _input_guard(model, guards):
    if not guards:
        return
    current = vars(model).get("forward")
    if is_setup(current) and hasattr(current, "input_guards"):
        if current.input_guards != guards:
            raise ValueError("setup requires different input extents on this model")
    else:
        return GuardedForward(model, guards)


APPLIED = "tensor_engine_applied"     # the model attribute an `Applied` marker is held in


class Applied:
    """Marks a model whose setup multipliers are applied (held as its attribute `APPLIED`, not a hook: a hook on the
    model would break torch.export's whole-graph capture), so a second `apply_multipliers` is refused even where the
    plan has no multiplier to register; ``writes``: the numeric constants it wrote, (module path, attribute, traced
    value, value)."""
    tensor_engine_setup = True

    def __init__(self, writes=()):
        self.writes = tuple(writes)


def is_setup(value):
    """Whether ``value`` belongs to engine setup or a generated file's copy."""
    return getattr(type(value), "tensor_engine_setup", False) is True


def original_parameter_name(name):
    """A parameter's name before torch parametrization renamed it (``a.parametrizations.w.original`` -> ``a.w``)."""
    parts = name.split(".")
    if len(parts) >= 3 and parts[-1] == "original" and parts[-3] == "parametrizations":
        return ".".join(parts[:-3] + parts[-2:-1])
    return name


def parameters(model):
    """Every parameter name of ``model`` as built (tied names too, parametrized ones by their original name) -> its
    leaf, in registration order whatever setup parametrized (each `Scale` keeps its parameter's place)."""
    inside = {id(m) for module in model.modules() if torch.nn.utils.parametrize.is_parametrized(module)
              for m in module.parametrizations.modules()}       # parametrizations' own containers and steps
    found = {}
    for path, module in model.named_modules(remove_duplicate=False):
        if id(module) in inside:
            continue
        own = [(name, p) for name, p in module._parameters.items() if p is not None]
        if torch.nn.utils.parametrize.is_parametrized(module):
            moved = []
            for name, steps in module.parametrizations.items():
                if not hasattr(steps, "original"):
                    raise ValueError(f"{path}.{name}: a parametrization with several originals is not setup's")
                moved.append((steps[0].position if is_setup(steps[0]) else len(own) + len(moved), name, steps.original))
            for position, name, original in sorted(moved, key=lambda item: item[0]):
                own.insert(position, (name, original))
        for name, p in own:
            found[f"{path}.{name}" if path else name] = p
    return found


def unique(named):
    """The first name of each leaf in ``named`` (`parameters`): one entry per tensor the optimizer steps."""
    seen, out = set(), {}
    for name, p in named.items():
        if id(p) not in seen:
            seen.add(id(p))
            out[name] = p
    return out


def _named(model, names):
    """`parameters`, refused unless it has every name of ``names`` (a plan made for another model)."""
    params = parameters(model)
    if missing := [name for name in names if name not in params]:
        raise ValueError(f"the model has no parameters {missing}: the plan was made for another model")
    return params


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
def init_(model, plan, input_guards=()):
    """Re-initialise ``model``'s parameters by ``plan``'s (name, kind, value) operations in order (`SetupPlan.init`)."""
    guard = _input_guard(model, input_guards)
    params = _named(model, [name for name, _, _ in plan])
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
    if guard is not None:
        model.forward = guard


def param_groups(model, groups, input_guards=()):
    """``groups`` (`SetupPlan.groups`: each names its parameter) with each one's tensor, for an optimizer."""
    guard = _input_guard(model, input_guards)
    params = _named(model, [group["name"] for group in groups])
    if guard is not None:
        model.forward = guard
    return [{"params": [params[group["name"]]], **group} for group in groups]


def apply_multipliers(model, parameter_multipliers, factors, writes=(), input_guards=()):
    """Register each parameter use's multiplier (a `Scale` parametrization, by original name) and each free module's
    factor (a `FactorHook`), and write each numeric constant of ``writes`` ((module path, attribute, traced value,
    value)), once: a model already set up is refused before any change. Returns the hooks' handles.

    Parametrization renames state-dict keys from ``module.weight`` to ``module.parametrizations.weight.original``;
    save and load checkpoints in the same parametrization state."""
    if any(is_setup(getattr(module, APPLIED, None)) for module in model.modules()):
        raise ValueError("setup multipliers are already applied to this model; apply multipliers only once")
    guard = _input_guard(model, input_guards)
    modules = dict(model.named_modules(remove_duplicate=False))
    paths = {name: (name.rsplit(".", 1) if "." in name else ("", name)) for name in parameter_multipliers}
    if unknown := [name for name, (path, _) in paths.items() if path not in modules] + \
            [name for name in factors if name not in modules] + [path for path, *_ in writes if path not in modules]:
        raise ValueError(f"multipliers name no module of the model: {unknown}")
    registrations = {}      # one per physical attribute: a module reachable by two paths is parametrized once
    for name, (path, attribute) in paths.items():
        module, value = modules[path], parameter_multipliers[name]
        if torch.nn.utils.parametrize.is_parametrized(module, attribute):
            raise ValueError(f"{name}: a parametrization is already registered; set up a freshly built model")
        live = [key for key, p in module._parameters.items() if p is not None]
        known = registrations.setdefault((id(module), attribute),
                                         (name, module, attribute, value, live.index(attribute)))
        if known[3] != value:
            raise ValueError(f"{known[0]} and {name} are one attribute with multipliers {known[3]} and {value}")
    hooked = [(modules[name], value) for name, value in factors.items()]
    if held := [(path, name) for path, name, traced, _ in writes if getattr(modules[path], name) != traced]:
        raise ValueError(f"numeric constants {held} no longer hold their traced values: set up a freshly built model")
    for _, module, attribute, value, position in registrations.values():
        torch.nn.utils.parametrize.register_parametrization(module, attribute, Scale(value, position))
    for path, name, _, value in writes:
        setattr(modules[path], name, value)
    if guard is not None:
        model.forward = guard
    setattr(model, APPLIED, Applied(writes))
    return [module.register_forward_hook(FactorHook(value)) for module, value in hooked]
