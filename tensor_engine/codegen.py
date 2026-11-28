"""Codegen: the engine's rules for one concrete model, rendered as a standalone Python file (done P3.19, docs/done.md).

`generate` evaluates, for a traced model (`frontend.Traced`) at a target scale, everything the engine would do
to it at run time:
  * the init of every parameter (`Traced.init_`);
  * the derived multipliers: marker multipliers as `Traced.set_multipliers` sets them, and the derived factors of the
    ``free`` modules (`frontend.trace(free=...)`, `Derivation.factors`), applied to each module's output;
  * the optimizer param groups (`Traced.param_groups`, optionally with the weight decay rule).
`Generated.source()` is a Python module that does the same with plain torch, so a training script needs no engine
import:

    from tensor_engine.codegen import generate
    code = generate(traced, model, rules, scale={"width": 1024}, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                    optimizer=ADAM, torch_optimizer=torch.optim.AdamW, reference=traced.bases,
                    factors=derivation.factors,
                    premises=coefficient_premises(derivation), numeric_scales=derivation.numeric_scales)
    code.write("mup_rules.py")

    # in the training script
    import mup_rules
    mup_rules.init_(model)                      # = traced.init_(model, rules, {"width": 1024})
    # = traced.param_groups(model, rules, {"width": 1024}, 3e-3, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99),
    #   reference=traced.bases); any class but AdamW is refused
    groups = mup_rules.param_groups(model, torch.optim.AdamW)
    mup_rules.apply_multipliers(model)           # gauge multipliers and free-module factors
    opt = torch.optim.AdamW(groups)

The values are the engine's, computed once at generation. The generated file reproduces `Traced.init_` (the same
torch RNG calls in the same order, so the same tensors) and `Traced.param_groups` (the same groups, in the same order)
exactly. Only plain torch optimizers' groups are emitted: parameters whose rule says its update is not a plain
per-parameter step (`Rule.plain_step`: a sphere, Muon, a preconditioner) are refused, since their update config is an
engine object (`EngineOptimizer`) and stays with the engine. The stock class is checked to execute each group's
step: on a probe, it and `EngineOptimizer` on the engine's group must agree (`generate`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import torch
import torch.nn as nn

from .assumptions import MAXIMALITY_UNCHECKED, Stated
from .errors import UnsupportedMeasurementError
from .exponents import Envelope, Mono, moved
from .frontend import original_parameter_name
from .init_law import InitLaw, plan_stated, stated
from .parameterization import Rule, require_factor_branch, rule_for, unit_stated, unreached_stated
from .torch_optim import EngineOptimizer

_HEADER = '''"""{title}.

Applies the engine's init, multipliers and optimizer param groups without importing the engine.
Regenerate instead of editing."""
import torch

'''

_RUNTIME = '''

@torch.no_grad()
def init_(model):
    """Re-initialise fresh parameters; pretrained checkpoint parameters are omitted."""
    params = _parameters_by_original_name(model)
    own = {name: float(params[name].double().pow(2).mean().sqrt()) for name, kind, _ in INIT if kind == "rescaled"}
    zero = [name for name, rms in own.items() if rms == 0]
    if zero:        # checked before any change, so a refusal leaves the model as it was
        raise ValueError(f"{', '.join(zero)}: base init kept and rescaled, but the module's tensor is zero")
    for name, kind, value in INIT:
        p = params[name]
        if kind == "zero":
            p.zero_()
        elif kind == "const":
            p.fill_(value)
        elif kind == "rescaled":
            p.mul_(value / own[name])
        elif kind == "orthogonal":
            std, members, rows = value
            for member in p.view(members, rows, -1):
                draw = torch.empty(member.shape, dtype=torch.promote_types(p.dtype, torch.float32), device=p.device)
                member.copy_(torch.nn.init.orthogonal_(draw, gain=std * max(member.shape) ** 0.5))
        elif kind == "uniform":
            p.uniform_(-3 ** 0.5 * value, 3 ** 0.5 * value)
        else:
            p.normal_(0.0, value)


def param_groups(model, optimizer_class):
    """One param group per trainable parameter, for ``optimizer_class``: the stock torch optimizer they were rendered
    for (OPTIMIZER), any other refused."""
    if optimizer_class is not getattr(torch.optim, OPTIMIZER["torch"].removeprefix("torch.optim.")):
        raise ValueError(f"these groups were rendered for {OPTIMIZER['torch']} (engine optimizer "
                         f"{OPTIMIZER['engine']}), not {optimizer_class!r}: pass {OPTIMIZER['torch']}")
    params = _parameters_by_original_name(model)
    return [{"params": [params[g["name"]]], **g} for g in GROUPS]


def _parameters_by_original_name(model):
    suffix = ".original"
    marker = ".parametrizations."
    result = {}
    for name, parameter in model.named_parameters():
        parametrized = name.startswith("parametrizations.") or marker in name
        if parametrized and name.endswith(suffix):
            prefix, attribute = (("", name[:-len(suffix)].removeprefix("parametrizations."))
                                 if name.startswith("parametrizations.") else
                                 name[:-len(suffix)].rsplit(marker, 1))
            name = f"{prefix}.{attribute}" if prefix else attribute
        result[name] = parameter
    return result


class _Scale(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, parameter):
        return parameter * self.value


def apply_multipliers(model):
    """Apply parameter and free-module multipliers once, in any order relative to init_/param_groups.

    Parameterization renames state-dict keys from ``module.weight`` to
    ``module.parametrizations.weight.original``; save and load in the same parametrization state.
    """
    modules = dict(model.named_modules())
    registrations = []
    for name, value in PARAMETER_MULTIPLIERS.items():
        path, attribute = name.rsplit(".", 1) if "." in name else ("", name)
        module = modules[path]
        if torch.nn.utils.parametrize.is_parametrized(module, attribute):
            raise ValueError(f"{name}: a parameterization is already registered; apply multipliers only once")
        registrations.append((module, attribute, value))
    factor_modules = [(modules[name], k) for name, k in FACTORS.items()]
    for module, attribute, value in registrations:
        torch.nn.utils.parametrize.register_parametrization(module, attribute, _Scale(value))
    return [module.register_forward_hook(lambda module, args, out, k=k: out * k)
            for module, k in factor_modules]


def set_multipliers(store=None):
    """Write the marker multipliers into ``store`` (a dict the model reads). Default: the table of the engine's
    `multiplier` markers, which a model with markers has imported (a model without markers needs no engine)."""
    if not MULTIPLIERS:
        return
    if store is None:
        from tensor_engine.frontend import set_multiplier_values
        set_multiplier_values(MULTIPLIERS)
    else:
        store.update(MULTIPLIERS)
'''


@dataclass(frozen=True)
class Generated:
    """A model's engine-derived setup, as plain values.

    ``init``: (torch parameter name, kind, value) in `named_parameters` order; kind "zero", "const" (fill with
    value), "rescaled" (the module's tensor scaled to RMS value), "normal" or "uniform" (std value) or "orthogonal"
    ((std, members, rows), `init_law.orthogonal_`).
    ``multipliers``: marker name -> value (`frontend.multiplier`). ``factors``: free module
    name -> its derived multiplier (`frontend.trace(free=...)`), applied to the module's output.
    ``parameter_multipliers`` maps each torch parameter use to its gauge multiplier. ``groups`` has one dict per
    param group (its torch parameter ``name`` and scalar hyperparameters). ``optimizer``: the engine descriptor's name
    ("engine") and the stock torch optimizer class the groups are bound to ("torch"). ``qualified_by``: torch
    parameter, marker or free module name -> the premises qualifying its coefficients
    (`parameterization.coefficient_premises`).
    ``stated``: what the init law's limits, the init plan and the coefficients assume (`Traced.init_`'s, and every
    premise in ``qualified_by``; not part of the generated file)."""
    init: tuple[tuple[str, str, float | tuple[float, int, int]], ...]
    multipliers: dict[str, float] = field(default_factory=dict)
    factors: dict[str, float] = field(default_factory=dict)
    parameter_multipliers: dict[str, float] = field(default_factory=dict)
    numeric_constants: dict[str, dict] = field(default_factory=dict)
    groups: tuple[dict, ...] = ()
    optimizer: dict[str, str] = field(default_factory=dict)
    qualified_by: dict[str, tuple[str, ...]] = field(default_factory=dict)
    note: str = ""
    stated: tuple[Stated, ...] = ()

    def source(self) -> str:
        """A standalone Python module (imports torch only) applying this setup."""
        def block(items):
            return "".join(f"    {item!r},\n" for item in items)

        title = "Generated by tensor_engine.codegen" + (f": {self.note}" if self.note else "")
        data = ("# (torch parameter name, kind, value): kind 'zero', 'const' (fill), 'rescaled' (the module's tensor "
                "scaled to RMS value), 'normal' or 'uniform' (std) or 'orthogonal' ((std, members, rows): each member "
                "matrix orthogonal at entry RMS std)\n"
                f"INIT = [\n{block(self.init)}]\n\n"
                "# multiplier markers -> value\n"
                f"MULTIPLIERS = {dict(sorted(self.multipliers.items()))!r}\n\n"
                "# free module -> derived multiplier of its output\n"
                f"FACTORS = {dict(sorted(self.factors.items()))!r}\n\n"
                "# torch parameter use -> gauge multiplier\n"
                f"PARAMETER_MULTIPLIERS = {dict(sorted(self.parameter_multipliers.items()))!r}\n\n"
                "# numeric op constants for the user module to apply\n"
                f"NUMERIC_CONSTANTS = {dict(sorted(self.numeric_constants.items()))!r}\n\n"
                "# the engine optimizer descriptor and the stock torch optimizer class the groups are rendered for\n"
                f"OPTIMIZER = {self.optimizer!r}\n\n"
                f"GROUPS = [\n{block(self.groups)}]\n\n"
                f"# torch parameter, marker or free module -> premises qualifying its coefficients above\n"
                f"# ({MAXIMALITY_UNCHECKED})\n"
                f"QUALIFIED_BY = {dict(sorted(self.qualified_by.items()))!r}\n")
        return _HEADER.format(title=title) + data + _RUNTIME

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.source(), encoding="utf-8", newline="\n")
        return path

    def load(self) -> dict:
        """The generated module's namespace (executed in isolation), e.g. to check it against the engine."""
        namespace: dict = {"__name__": "tensor_engine_codegen_generated"}
        exec(compile(self.source(), "<codegen>", "exec"), namespace)  # test-select: tensor_engine.frontend
        return namespace


# past every step-count switch of a torch.optim class: RAdam runs its unrectified step lr * m_hat while rho_t <= 5,
# through step 5 for beta2 >= 0.9 and step 9 for beta2 >= 0.7 (longer as beta2 nears 2/3)
_PROBE_STEPS = 10
_PROBE_SIDE = 8         # each probe dim capped: a plain step is entrywise, so only the ndim and size-1 dims matter


def _probe_start(shape) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)


def _largest(x: torch.Tensor) -> float:
    return float(x.abs().max()) if x.numel() else 0.0


def _probe(optimizer_class: type, group: dict, shape) -> torch.Tensor:
    """A float64 probe of ``shape`` after `_PROBE_STEPS` steps of ``optimizer_class`` given ``group`` (its params
    replaced), on fixed-seed gradients whose entries spread around the group's eps (so its damping acts) or 1."""
    probe = torch.nn.Parameter(_probe_start(shape))
    run = optimizer_class([{**group, "params": [probe]}])
    draws = torch.Generator().manual_seed(1)
    level = group.get("eps") or 1.0
    for _ in range(_PROBE_STEPS):
        spread = 10 ** (4 * torch.rand(shape, generator=draws, dtype=torch.float64) - 2)
        probe.grad = level * spread * torch.randn(shape, generator=draws, dtype=torch.float64)
        run.step()
    return probe.detach()


_RENDERED_GROUP_KEYS = ("name", "lr", "betas", "eps", "weight_decay", "gradient_coupled_l2", "verification")


def generate(traced, model: nn.Module, rules: Mapping[str, Rule], scale: Mapping[str, float], base_lr: float,
             base_eps: float | None = None,
             factors: Mapping[str, Mono | Envelope] | None = None, base_weight_decay: float | None = None,
             *, optimizer, torch_optimizer: type, reference: Mapping[str, float], base_betas: tuple[float, float],
             numeric_scales: Mapping[tuple[str, str], tuple[Mono, str]], base_steps: float | None = None,
             init_law: InitLaw | str = InitLaw.GAUSSIAN,
             premises: Mapping[str, tuple[Stated, ...]], branches=None, derivation=None,
             seq_len: int | None = None, confirmed: frozenset[str] = frozenset(),
             reference_confirmed: frozenset[str] = frozenset()) -> Generated:
    """Render a traced model's initialization, multipliers, numeric constants, and optimizer groups at one shape.

    ``numeric_scales`` must be the corresponding derivation's complete mapping; unsupported transforms are rejected.
    ``optimizer``, ``reference``, ``base_betas``: as `Traced.param_groups`'s (only its plain per-group values are
    rendered); ``torch_optimizer``: the stock torch optimizer class (one torch.optim exports) the generated
    `param_groups` is bound to, refused unless, given each generated group, it moves a probe of the parameter's ndim
    (each dim capped at `_PROBE_SIDE`) as `EngineOptimizer` on the engine's group does over `_PROBE_STEPS` fixed-seed
    steps; a finite probe certifies nothing beyond its horizon (a class switching its step later passes it);
    ``init_law``: as `Traced.init_`'s.
    ``premises``: the derivation's `parameterization.coefficient_premises` (or `rules_data.LoadedRules.premises`), read
    for every coefficient rendered. ``branches``: ``factors``' derivation's `parameterization.factor_branches`, checked at ``scale``
    (`require_factor_branch`). ``derivation``, with ``seq_len``: for a unit gauge's rules, what its op constants are
    computed from (`Traced.parameter_multipliers`). ``confirmed``, ``reference_confirmed``: as `Traced.param_groups`
    reads them at ``scale`` and ``reference``.
    """
    unsupported = [name for name, rule in rules.items() if rule.lr is not None and not rule.plain_step]
    if unsupported:
        raise UnsupportedMeasurementError("codegen supports only plain per-group lr/eps/weight_decay optimizers, but "
                                          f"{unsupported} are updated by an engine transform or sphere: use "
                                          "EngineOptimizer")
    if not (isinstance(torch_optimizer, type) and issubclass(torch_optimizer, torch.optim.Optimizer)
            and torch_optimizer is not torch.optim.Optimizer and torch_optimizer in vars(torch.optim).values()):
        raise ValueError(f"torch_optimizer {torch_optimizer!r} is no stock torch optimizer class (one torch.optim "
                         "exports): the generated groups are bound to one")
    factors = dict(factors or {})
    ratios = traced.ratios(scale, set())
    init = traced.init_plan(model, rules, scale, init_law, confirmed)

    reached = traced.reached
    markers = [name for name in traced.multiplier_names if name in reached.tensors]
    missing = [name for name in markers if name not in factors]
    if missing:
        raise ValueError(f"the model has multiplier markers {missing}: pass the derivation's factors")
    missing = [name for name in traced.free_modules if name in reached.tensors and name not in factors]
    if missing:
        raise ValueError(f"the model has free modules {missing}: pass the derivation's factors")
    modules = dict(model.named_modules())
    if unknown := [name for name in factors if name not in markers and name not in modules]:
        raise ValueError(f"derived factors {unknown} name no module of the model: codegen applies factors to modules")
    if factors:
        if branches is None:
            raise ValueError("derived factors are checked against their crossovers: pass branches=factor_branches(d)")
        require_factor_branch(branches, list(factors), ratios, confirmed)
    multipliers = {name: moved(factors[name], ratios, name) for name in markers}
    free = {name: moved(factor, ratios, name) for name, factor in factors.items() if name not in markers}

    engine_groups = traced.param_groups(model, rules, scale, base_lr, base_eps, optimizer=optimizer,
                                        base_weight_decay=base_weight_decay, reference=reference,
                                        base_betas=base_betas, base_steps=base_steps,
                                        confirmed=confirmed, reference_confirmed=reference_confirmed)
    groups = [{k: v for k, v in group.items() if k in _RENDERED_GROUP_KEYS} for group in engine_groups]
    for engine_group, group in zip(engine_groups, groups):     # each group's step, run both ways on a probe
        shape = tuple(min(size, _PROBE_SIDE) for size in engine_group["params"][0].shape)
        # member_shape counts the full tensor's members and rows; group_ndim / out_ndim lay out the capped one alike
        engine_probe = {k: v for k, v in engine_group.items() if k != "member_shape"}
        refusal = (f"{group['name']}: torch.optim.{torch_optimizer.__name__} given the generated group "
                   f"{ {k: v for k, v in group.items() if k != 'name'} } does not execute the step of engine optimizer "
                   f"{optimizer.name} (`EngineOptimizer` on its derived group)")
        executed = _probe(EngineOptimizer, engine_probe, shape)
        try:
            stock = _probe(torch_optimizer, group, shape)
        except Exception as error:      # e.g. a class needing a closure or sparse gradients
            raise ValueError(f"{refusal}: it fails on it ({error})") from error
        # both are float64 runs of one step formula, apart only by rounding: the parameter's two roundings a step (decay,
        # subtract) in each run, <= 2 eps of its size a step (16: 8x headroom); the step's own few tens of ops,
        # <= 1e2 eps of it (1e-12: 50x headroom), 1e9 below a 1e-3 relative difference of step formulas at any lr
        start = _probe_start(shape)
        eps64 = torch.finfo(torch.float64).eps
        bound = 16 * _PROBE_STEPS * eps64 * _largest(start) + 1e-12 * _largest(executed - start)
        if not _largest(executed - stock) <= bound:
            raise ValueError(f"{refusal}: the generated groups would not run the derived update")

    note = f"scale {dict(scale)}"
    owners, trainable = {}, {}      # coefficient owner by torch parameter, marker or free module name
    for stored_name, p in model.named_parameters():
        name = original_parameter_name(stored_name)
        if (engine := traced.engine_name(name)) in traced.graph.params:   # else no coefficient (a frozen zero bias)
            owners[name], trainable[engine] = engine, p.requires_grad
    if missing := sorted({*owners.values(), *multipliers, *free} - premises.keys()):
        raise ValueError(f"coefficients {missing} have no premises: pass the derivation's `coefficient_premises`")
    if shared := sorted(name for name in owners.keys() & {*multipliers, *free}
                        if premises[owners[name]] != premises[name]):
        raise ValueError(f"factors {shared} are named as torch parameters with other premises")
    owners |= {name: name for name in (*multipliers, *free)}
    if differ := [name for name, grad in trainable.items()
                  if rule_for(rules, name, grad).qualified_by != premises[name]]:
        raise ValueError(f"the rules of {differ} carry other premises than the given ones: pass the "
                         "`coefficient_premises` of the derivation they render")
    qualified_by = {name: tuple(f"{item.name}: {item.statement}" for item in premises[owner])
                    for name, owner in owners.items() if premises[owner]}
    parameter_multipliers = traced.parameter_multipliers(model, rules, ratios, derivation, seq_len, init_law,
                                                         confirmed)
    from .primitives import of
    expected_scales = {(op.output.name, attribute): value for op in reached.ops
                       for attribute, value in of(op).numeric_scales(op, reached).items()}
    if dict(numeric_scales) != expected_scales:
        raise ValueError("numeric_scales must equal the traced graph's complete derived numeric constants")
    ops = {op.output.name: op for op in reached.ops}
    numeric_constants = {}
    for (output, attribute), (scale, reason) in numeric_scales.items():
        numeric_constants[f"{output}.{attribute}"] = {
            "value": ops[output].attrs[attribute] * moved(scale, ratios, f"{output}.{attribute}"),
            "scale": str(scale),
            "reason": reason,
        }
    return Generated(init=tuple(init), multipliers=multipliers, factors=free,
                     parameter_multipliers=parameter_multipliers, numeric_constants=numeric_constants,
                     groups=tuple(groups), qualified_by=qualified_by, note=note,
                     optimizer={"engine": optimizer.name, "torch": f"torch.optim.{torch_optimizer.__name__}"},
                     stated=stated(init_law, traced.graph) + plan_stated(init) + unreached_stated(rules)
                     + unit_stated(rules)
                     + tuple(dict.fromkeys(s for owner in owners.values() for s in premises[owner])))
