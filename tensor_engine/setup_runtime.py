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


APPLIED = "tensor_engine_applied"     # the model attribute an `Applied` marker is held in


class Applied:
    """Marks a model whose setup multipliers are applied (held as its attribute `APPLIED`), so a second
    `apply_multipliers` is refused even where the plan has no multiplier to register, and records what was applied
    (`require_applied`): ``parameter_multipliers``, ``markers`` and ``writes`` (module path, attribute, traced value,
    value); ``inputs``: what the engine's plan was computed from (None from a generated file)."""
    tensor_engine_setup = True

    def __init__(self, parameter_multipliers, markers, writes, inputs=None):
        self.parameter_multipliers, self.markers = dict(parameter_multipliers), dict(markers)
        self.writes, self.inputs = tuple(map(tuple, writes)), inputs


def is_setup(value):
    """Whether ``value`` is a `Scale`, `markers.MarkerScope` or `Applied` (the engine's or a generated file's copy)."""
    return getattr(type(value), "tensor_engine_setup", False) is True


def applied(model):
    """``model``'s `Applied` marker (`apply_multipliers` on the model itself), or None."""
    found = getattr(model, APPLIED, None)
    return found if is_setup(found) else None


def require_applied(model, parameter_multipliers, markers, writes):
    """Raise unless ``model``'s applied multipliers are these, or none are applied and none are needed."""
    found = applied(model)
    if found is None:
        if parameter_multipliers or markers or writes:
            raise ValueError("the plan has multipliers, markers or numeric writes that apply_multipliers sets and the "
                             "model has none applied: call apply_multipliers first")
        return
    differ = [what for what, have, want in (("parameter multipliers", found.parameter_multipliers,
                                             dict(parameter_multipliers)),
                                            ("markers", found.markers, dict(markers)),
                                            ("numeric writes", found.writes, tuple(map(tuple, writes))))
              if have != want]
    if differ:
        raise ValueError(f"the model's applied {', '.join(differ)} are not this plan's: set up a freshly built model "
                         "with the rules, factors and scale you initialise and group it with")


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


def _named(model, shapes):
    """`parameters`, refused unless they are ``shapes``' names at its shapes (a plan for another model or scale)."""
    params = parameters(model)
    found = {name: tuple(p.shape) for name, p in params.items()}
    if found != {name: tuple(shape) for name, shape in shapes.items()}:
        differ = sorted(name for name in found.keys() | shapes.keys() if found.get(name) != tuple(shapes.get(name, ())))
        raise ValueError(f"the model's parameters {differ} are not the plan's (names and shapes): the plan was made "
                         "for another model or scale")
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
def init_(model, plan, shapes):
    """Re-initialise ``model``'s parameters by ``plan``'s (name, kind, value) operations in order (`SetupPlan.init`),
    on a model whose parameters have ``shapes`` (`SetupPlan.shapes`)."""
    params = _named(model, shapes)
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


def param_groups(model, groups, shapes):
    """``groups`` (`SetupPlan.groups`: each names its parameter) with each one's tensor, for an optimizer."""
    params = _named(model, shapes)
    return [{"params": [params[group["name"]]], **group} for group in groups]


def apply_multipliers(model, shapes, parameter_multipliers, writes, markers, inputs=None):
    """Register each parameter use's multiplier (a `Scale` parametrization, by original name; a free factor is its tied
    use's), write each numeric constant of ``writes`` ((module path, attribute, traced value, value)) and scope the
    ``markers``' values to the model's forward (`markers.MarkerScope`), once: a model already set up is refused before
    any change. ``inputs``: recorded in its `Applied`.

    Parametrization renames state-dict keys from ``module.weight`` to ``module.parametrizations.weight.original``;
    save and load checkpoints in the same parametrization state."""
    if applied(model) is not None:
        raise ValueError("setup multipliers are already applied to this model; apply multipliers only once")
    _named(model, shapes)
    modules = dict(model.named_modules(remove_duplicate=False))
    paths = {name: (name.rsplit(".", 1) if "." in name else ("", name)) for name in parameter_multipliers}
    if unknown := [name for name, (path, _) in paths.items() if path not in modules] + \
            [path for path, *_ in writes if path not in modules]:
        raise ValueError(f"multipliers name no module of the model: {unknown}")
    registrations = {}      # one per physical attribute: a module reachable by two paths is parametrized once
    for name, (path, attribute) in paths.items():
        module, value = modules[path], parameter_multipliers[name]
        if torch.nn.utils.parametrize.is_parametrized(module, attribute):
            raise ValueError(f"{name}: a parametrization is already registered; set up a freshly built model")
        live = [key for key, p in module._parameters.items() if p is not None]
        if attribute not in live:
            raise ValueError(f"{name}: its use reads no parameter attribute of {path or 'the model'}, where its "
                             "multiplier would be registered")
        known = registrations.setdefault((id(module), attribute),
                                         (name, module, attribute, value, live.index(attribute)))
        if known[3] != value:
            raise ValueError(f"{known[0]} and {name} are one attribute with multipliers {known[3]} and {value}")
    if held := [(path, name) for path, name, traced, _ in writes if getattr(modules[path], name) != traced]:
        raise ValueError(f"numeric constants {held} no longer hold their traced values: set up a freshly built model")
    for _, module, attribute, value, position in registrations.values():
        torch.nn.utils.parametrize.register_parametrization(module, attribute, Scale(value, position))
    for path, name, _, value in writes:
        setattr(modules[path], name, value)
    if markers:     # read by the engine's `multiplier`, so scoped by the engine's own module, which the model imports
        from tensor_engine.markers import MarkerScope
        values = dict(markers)
        for module in model.modules():
            module.register_forward_pre_hook(MarkerScope(values, True))
            module.register_forward_hook(MarkerScope(values, False), always_call=True)
    setattr(model, APPLIED, Applied(parameter_multipliers, markers, writes, inputs))
