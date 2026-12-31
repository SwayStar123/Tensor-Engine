"""One model's setup at one scale as plain values (`SetupPlan`), computed by `setup_plan` from a trace, its rules and
the target build. `frontend.Traced`'s setup steps and `codegen` both apply it with `setup_runtime`."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from operator import itemgetter
from types import MappingProxyType
from typing import Callable, Mapping

import torch.nn as nn

from . import core
from .assumptions import Stated
from .calculus import Optimizer
from .errors import DerivationError, FrontendError
from .exponents import Envelope, Mono, joint, moved
from .finite_width import branches_stated
from .init_law import InitLaw, plan_stated, stated
from .parameterization import (Rule, qualified_stated, require_branch, require_factor_branch, rule_for, unit_rules,
                               unit_stated, unreached_stated)
from .primitives import of
from .primitives.route import Run
from .setup_runtime import applied, parameters, require_applied
from .solve import Derivation, _growth_limits, require_ray_domain
from .verification import Level


@dataclass(frozen=True)
class Multipliers:
    """What the multipliers are read from: the derivation's ``factors`` and their ``branches``
    (`parameterization.factor_branches`), and for a unit gauge's rules the ``derivation`` and ``seq_len`` its op
    constants are computed at."""
    factors: Mapping[str, Mono | Envelope] = field(default_factory=dict)
    branches: Mapping[str, tuple] | None = None
    derivation: Derivation | None = None
    seq_len: int | None = None


@dataclass(frozen=True)
class Groups:
    """The base optimizer values the param groups are rendered from (`Traced.param_groups`)."""
    base_lr: float | Mapping[str, float]          # each base: one value, or one per engine name
    base_betas: tuple[float, float] | Mapping[str, tuple[float, float]]
    reference: Mapping[str, float]
    base_eps: float | Mapping[str, float] | None = None
    optimizer: Optimizer | None = None
    base_weight_decay: float | Mapping[str, float | None] | None = None
    base_steps: float | Run | tuple[float, float] | None = None
    reference_confirmed: frozenset[str] = frozenset()
    stock: bool = False         # a torch.optim class's groups (`torch_bridge.param_groups`)
    moving: Callable = joint    # how each coefficient is rendered at the ratios (`torch_bridge.param_groups`)


@dataclass(frozen=True)
class SetupPlan:
    """``init``: (original parameter name, kind, value) per fresh parameter, in `setup_runtime.parameters` order; kind
    "zero", "const" (fill), "rescaled" (the module's tensor scaled to RMS value), "normal" or "uniform" (std) or
    "orthogonal" ((std, members, rows), `setup_runtime.orthogonal_`). ``parameter_multipliers``: original parameter name
    -> its use's non-unit multiplier, a tied use's free factor in it. ``multipliers``: marker -> value
    (`frontend.multiplier`). ``factors``: free factor -> its value (in ``parameter_multipliers``). ``shapes``: original
    parameter name -> its stored shape, which every step requires of the model. ``numeric_constants``: op attribute ->
    its value at the target, its derived scale, the forward's own law (`Traced.numeric_laws`) and why
    (`Primitive.numeric_scales`); ``writes``: (module path, attribute, traced value, value) of each one the forward
    holds at its traced value, which setup writes
    (`Traced.numeric_writes`; one the forward computes off its scale is refused). ``groups``: one per optimised
    parameter, naming it (`torch_bridge.param_groups`, without tensors). ``qualified_by``: coefficient owner -> its
    premises' statements; ``verification``: coefficient owner -> its init std's and multiplier's, or factor's,
    `verification.Level` (a group carries its step's); ``issues``: the derivation's unresolved issues the coefficients
    rest on (`Verification.issues`). ``stated``: what the plan rests on. A section not asked for is None."""
    numeric_constants: Mapping[str, Mapping]
    shapes: Mapping[str, tuple[int, ...]]
    writes: tuple[tuple[str, str, float, float], ...] = ()
    init: tuple | None = None
    parameter_multipliers: Mapping[str, float] | None = None
    multipliers: Mapping[str, float] | None = None
    factors: Mapping[str, float] | None = None
    groups: tuple[Mapping, ...] | None = None
    qualified_by: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    verification: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    issues: tuple[str, ...] = ()
    stated: tuple[Stated, ...] = ()



def setup_plan(traced, model: nn.Module, rules: Mapping[str, Rule], scale: Mapping[str, float], *,
               init_law: InitLaw | str = InitLaw.GAUSSIAN, confirmed: frozenset[str] = frozenset(), init: bool = False,
               multipliers: Multipliers | None = None, groups: Groups | None = None,
               premises: Mapping[str, tuple[Stated, ...]] | None = None, branches: dict | None = None) -> SetupPlan:
    """The plan of ``model`` (a `Traced`'s module built at ``scale``, checked first) under ``rules``: the init
    (``init``), the multipliers (``multipliers``), the param groups (``groups``) and, always, the numeric constants.
    ``premises``: the derivation's `parameterization.coefficient_premises`, checked against the rules and read for
    ``qualified_by``. ``init_law``, ``confirmed``, ``branches``: as `Traced.init_` takes them. Without
    ``multipliers``, ``init`` and ``groups`` require the model's applied multipliers (`setup_runtime.Applied`) to be
    this plan's, computed from the inputs they were applied with."""
    _, ratios = traced._check_built_at(model, scale, frozenset())    # every section is for the traced model at scale
    reached = traced.reached
    require_ray_domain(_growth_limits(traced.graph), ratios)
    require_ray_domain(tuple(dict.fromkeys(limit for rule in rules.values() for limit in rule.ray_limits)), ratios)
    if multipliers is not None and (d := multipliers.derivation) is not None:
        require_ray_domain(d.ray_limits, ratios, d.outside_domain)
    constants, written = {}, {}
    for op in reached.ops:
        for attribute, (factor, reason) in of(op).numeric_scales(op, reached).items():
            key = f"{op.output.name}.{attribute}"
            if (law := traced.numeric_laws.get((op.output.name, attribute))) is None:
                raise FrontendError(f"{key}: the derivation scales it, but the trace read no law for it: declare it in "
                                    f"its surface's `numeric` arguments")
            forward = Mono.from_dict(law)       # the forward's own, over the probes
            constants[key] = MappingProxyType({
                "value": moved(factor, ratios, key, op.attrs[attribute]), "traced": op.attrs[attribute],
                "scale": str(factor), "law": str(forward), "reason": reason})
            if core.sign_of_product([(Fraction(ratios[a]), e) for a, e in (forward + -factor).powers]) == 0:
                continue            # the forward holds the derived value here (exactly)
            if law:
                raise FrontendError(f"{key}: the forward computes it as {Mono.from_dict(law)} of the scale, where the "
                                    f"derivation scales it as {factor} ({reason})")
            written[(op.output.name, attribute)] = constants[key]["value"]
    plan = {"numeric_constants": MappingProxyType(constants),
            "shapes": MappingProxyType({name: tuple(p.shape) for name, p in parameters(model).items()}),
            "writes": traced.numeric_writes(model, written) if written else ()}
    if multipliers is None and (init or groups is not None):
        if (found := applied(model)) is None:
            if pending := _unapplied(traced, rules, ratios, plan["writes"], confirmed):
                raise ValueError(f"the plan has {', '.join(pending)} that `apply_multipliers` may set (or refuse) and "
                                 "this model has none applied: call apply_multipliers first, then init_ and "
                                 "param_groups")
        elif found.inputs is None:
            raise ValueError("a generated file applied this model's multipliers: initialise and group it with that "
                             "file's init_ and param_groups")
        else:       # what this call's rules make of the inputs they were applied with (``init_law``: this call's)
            spec, *applied_with = found.inputs      # (rules, scale, init law) as `Traced.apply_multipliers` records
            law = InitLaw(init_law) if init else applied_with[2]
            if [dict(rules), dict(scale), law] == applied_with:
                expected = found.parameter_multipliers, found.markers
            else:
                expected = itemgetter("parameter_multipliers", "multipliers")(
                    _multipliers(traced, model, rules, scale, ratios, spec, law, confirmed))
            require_applied(model, *expected, plan["writes"])
    told = ()
    if init:
        branches = {} if branches is None else branches
        plan["init"] = tuple(traced.init_plan(model, rules, scale, init_law, confirmed, branches))
        told = (stated(init_law, traced.graph) + plan_stated(plan["init"]) + unreached_stated(rules)
                + qualified_stated(rules) + unit_stated(rules) + branches_stated(branches))
    if multipliers is not None:
        plan.update(_multipliers(traced, model, rules, scale, ratios, multipliers, init_law, confirmed))
    if groups is not None:
        plan["groups"] = tuple(MappingProxyType({k: v for k, v in group.items() if k != "params"})
                               for group in traced._groups(model, rules, scale, groups, confirmed))
    if premises is not None:
        owners = _owners(traced, model, rules, plan, premises)
        plan["qualified_by"] = MappingProxyType({
            name: tuple(item.line for item in premises[owner])
            for name, owner in owners.items() if premises[owner]})
        told += tuple(s for owner in owners.values() for s in premises[owner] if s not in told)
        plan.update(_verification(rules, owners))
    return SetupPlan(**plan, stated=tuple(dict.fromkeys(told)))


def _unapplied(traced, rules, ratios, writes, confirmed) -> list[str]:
    """What `apply_multipliers` may set that a model without it lacks: numeric writes, free factors, marker values,
    each parameter's non-unit multiplier (taken as non-unit where unresolvable here, or under a unit gauge, whose
    factors need the derivation; a build off its branch is refused); rules with `refused` set are skipped."""
    found = []
    if writes:
        found.append(f"numeric constants {sorted(path for path, *_ in writes)}")
    if factored := _free_factors(traced):
        found.append(f"factors {factored}")
    if marked := [name for name in traced.multiplier_names if name in traced.reached.tensors]:
        found.append(f"markers {marked}")
    if unit_rules(rules):
        found.append("unit-gauge multipliers")
    elif multiplied := [name for name, rule in rules.items() if name in traced.graph.params and not rule.refused
                        and _may_move(rule, ratios, confirmed)]:
        found.append(f"multipliers {sorted(multiplied)}")
    return found


def _may_move(rule, ratios, confirmed) -> bool:
    """Whether ``rule``'s multiplier may differ from 1 at ``ratios``: it does, or its value cannot be told here (which
    `apply_multipliers` resolves or refuses). A build off the branch it rests on is refused here, with its reason."""
    require_branch(rule, ratios, ("multiplier",), confirmed)
    try:
        return moved(rule.multiplier, ratios, f"{rule.param}.multiplier") != 1
    except DerivationError:
        return True


def _free_factors(traced) -> list[str]:
    """The reached free scales that are not markers: tied uses' derived factors."""
    reached = traced.reached
    return [op.output.name for op in reached.free_scales if op.output.name not in traced.multiplier_names]


def _multipliers(traced, model, rules, scale, ratios, spec: Multipliers, init_law, confirmed) -> dict:
    """The plan's multiplier sections, every factor checked before any is rendered; a free factor is executed on its
    tied use, so it multiplies that use's parameter multiplier (every block's, in a stack); a marker no loss reaches
    runs at 1.0."""
    reached = traced.reached.tensors
    factors = dict(spec.factors)
    markers = [name for name in traced.multiplier_names if name in reached]
    free = _free_factors(traced)
    if missing := [name for name in (*markers, *free) if name not in factors]:
        raise ValueError(f"the model has multiplier markers or free scales {missing}: pass the derivation's factors")
    if unknown := sorted(set(factors) - set(markers) - set(free)):
        raise ValueError(f"derived factors {unknown} are not this trace's reached markers or free scales")
    if factors:     # a constant factor too: the row it feeds may cross a floor (`require_factor_branch`)
        if spec.branches is None:
            raise ValueError("derived factors are checked against their crossovers: pass branches=factor_branches(d)")
        require_factor_branch(spec.branches, list(factors), ratios, confirmed)
    multiplied = traced.parameter_multipliers(model, rules, ratios, spec.derivation, spec.seq_len, init_law, confirmed)
    values = {name: moved(factors[name], ratios, name) for name in (*markers, *free)}
    calls = {}      # a free module's tied use -> its free scales: one per call of the module
    for name in free:
        calls.setdefault(traced.use_names[name], []).append(name)
    for use_name, names in calls.items():
        if len(factor := {values[name] for name in names}) > 1:
            raise ValueError(f"free scales {names} call one tied use {use_name} with factors {sorted(factor)}: its "
                             "one parameter multiplier executes a single factor")
        uses = [torch_name for torch_name in parameters(model) if traced._unstacked_name(torch_name) == use_name]
        if not uses:
            raise ValueError(f"{names[0]}: its tied use {use_name} is no parameter attribute of the free module, "
                             "where its factor would be registered: tie the weight as the module's own attribute "
                             "(module.weight = embedding.weight)")
        for use in uses:
            value = multiplied.pop(use, 1.0) * values[names[0]]
            if value != 1:
                traced.check_multiplier(use, value)
                multiplied[use] = value
    return {"parameter_multipliers": MappingProxyType(multiplied),
            "multipliers": MappingProxyType({name: values.get(name, 1.0) for name in traced.multiplier_names}),
            "factors": MappingProxyType({name: values[name] for name in free})}


def _verification(rules, owners: Mapping[str, str]) -> dict:
    """The plan's ``verification`` and ``issues`` sections; a marker's or free factor's level is the weakest of the
    rules' multipliers, which it multiplies."""
    found = {name: rule.verification for name, rule in rules.items() if rule.verification is not None}
    weakest = min((v["multiplier"].level for v in found.values() if "multiplier" in v), key=list(Level).index,
                  default=Level.UNDETERMINED)
    levels = {name: {"factor": weakest.value} if owner not in rules else
              {c: found[owner][c].level.value for c in ("init_std", "multiplier") if c in found.get(owner, {})}
              for name, owner in owners.items()}
    issues = dict.fromkeys(issue for v in found.values() for each in v.values() for issue in each.issues)
    return {"verification": MappingProxyType(levels), "issues": tuple(issues)}


def _owners(traced, model, rules, plan: dict, premises) -> dict[str, str]:
    """Coefficient owner of each torch parameter (original name), marker and free module the plan renders, checked
    against ``premises`` and the rules' own."""
    owners, trainable = {}, {}
    for name, p in parameters(model).items():
        if (engine := traced.engine_name(name)) in traced.graph.params:   # else no coefficient (a frozen zero bias)
            owners[name], trainable[engine] = engine, p.requires_grad
    factored = {*(name for name in plan.get("multipliers") or {} if name in traced.reached.tensors),
                *(plan.get("factors") or {})}
    if missing := sorted({*owners.values(), *factored} - premises.keys()):
        raise ValueError(f"coefficients {missing} have no premises: pass the derivation's `coefficient_premises`")
    if shared := sorted(name for name in owners.keys() & factored if premises[owners[name]] != premises[name]):
        raise ValueError(f"factors {shared} are named as torch parameters with other premises")
    if differ := [name for name, grad in trainable.items()
                  if rule_for(rules, name, grad).qualified_by != premises[name]]:
        raise ValueError(f"the rules of {differ} carry other premises than the given ones: pass the "
                         "`coefficient_premises` of the derivation they render")
    return owners | {name: name for name in factored}
