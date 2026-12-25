"""One model's setup at one scale as plain values (`SetupPlan`), computed by `setup_plan` from a trace, its rules and
the target build. `frontend.Traced`'s setup steps and `codegen` both apply it with `setup_runtime`."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Callable, Mapping

import torch.nn as nn

from . import core
from .assumptions import Stated
from .calculus import Optimizer
from .errors import DerivationError, FrontendError
from .exponents import Envelope, Mono, joint, moved
from .init_law import InitLaw, plan_stated, stated
from .parameterization import (Rule, qualified_stated, require_branch, require_factor_branch, rule_for, unit_rules,
                               unit_stated, unreached_stated)
from .primitives import of
from .primitives.route import Run
from .setup_runtime import is_applied, parameters
from .solve import Derivation, _growth_limits, require_ray_domain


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
    -> its use's non-unit multiplier. ``multipliers``: marker -> value (`frontend.multiplier`). ``factors``: free module
    path -> its output's derived factor (`free_factors`). ``numeric_constants``: op attribute -> its value at the
    target, its derived scale, the forward's own law (`Traced.numeric_laws`) and why (`Primitive.numeric_scales`);
    ``writes``: (module path, attribute, traced value, value) of each one the forward holds at its traced value, which
    setup writes
    (`Traced.numeric_writes`; one the forward computes off its scale is refused). ``groups``: one per optimised
    parameter, naming it (`torch_bridge.param_groups`, without tensors). ``qualified_by``: coefficient owner -> its
    premises' statements. ``stated``: what the plan rests on. A section not asked for is None."""
    numeric_constants: Mapping[str, Mapping]
    writes: tuple[tuple[str, str, float, float], ...] = ()
    init: tuple | None = None
    parameter_multipliers: Mapping[str, float] | None = None
    multipliers: Mapping[str, float] | None = None
    factors: Mapping[str, float] | None = None
    groups: tuple[Mapping, ...] | None = None
    qualified_by: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    stated: tuple[Stated, ...] = ()



def setup_plan(traced, model: nn.Module, rules: Mapping[str, Rule], scale: Mapping[str, float], *,
               init_law: InitLaw | str = InitLaw.GAUSSIAN, confirmed: frozenset[str] = frozenset(), init: bool = False,
               multipliers: Multipliers | None = None, groups: Groups | None = None,
               premises: Mapping[str, tuple[Stated, ...]] | None = None,
               markers: Mapping[str, float] | None = None) -> SetupPlan:
    """The plan of ``model`` (a `Traced`'s module built at ``scale``, checked first) under ``rules``: the init
    (``init``), the multipliers (``multipliers``), the param groups (``groups``) and, always, the numeric constants.
    ``premises``: the derivation's `parameterization.coefficient_premises`, checked against the rules and read for
    ``qualified_by``. ``init_law``, ``confirmed``: as `Traced.init_` takes them. ``markers``: the marker values
    `init` and ``groups`` read (`frontend.multiplier`'s table, of `SetAt` values); required without ``multipliers``."""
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
            "writes": traced.numeric_writes(model, written) if written else ()}
    if multipliers is None and (init or groups is not None):
        if not is_applied(model) and (pending := _unapplied(traced, rules, ratios, plan["writes"], confirmed)):
            raise ValueError(f"the plan has {', '.join(pending)} that `apply_multipliers` may set (or refuse) and this "
                             "model has none applied: call apply_multipliers first, then init_ and param_groups")
        if markers is None:
            raise ValueError("`init` and `groups` need the marker values: pass ``markers``")
        if problem := _unset_markers(traced, ratios, markers):
            raise ValueError(f"the model's multiplier {problem}: call `Traced.set_multipliers` at this scale first")
    told = ()
    if init:
        plan["init"] = tuple(traced.init_plan(model, rules, scale, init_law, confirmed))
        told = (stated(init_law, traced.graph) + plan_stated(plan["init"]) + unreached_stated(rules)
                + qualified_stated(rules) + unit_stated(rules))
    if multipliers is not None:
        plan.update(_multipliers(traced, model, rules, scale, ratios, multipliers, init_law, confirmed))
    if groups is not None:
        plan["groups"] = tuple(MappingProxyType({k: v for k, v in group.items() if k != "params"})
                               for group in traced._groups(model, rules, scale, groups, confirmed))
    if premises is not None:
        owners = _owners(traced, model, rules, plan, premises, multipliers)
        qualified = {name: tuple(dict.fromkeys(item for owner in owned for item in premises[owner]))
                     for name, owned in owners.items()}
        plan["qualified_by"] = MappingProxyType({
            name: tuple(item.line for item in items) for name, items in qualified.items() if items})
        told += tuple(s for items in qualified.values() for s in items if s not in told)
    return SetupPlan(**plan, stated=tuple(dict.fromkeys(told)))


def _unapplied(traced, rules, ratios, writes, confirmed) -> list[str]:
    """What `apply_multipliers` may set that a model without it lacks: numeric writes, free modules' factors, each
    parameter's non-unit multiplier (taken as non-unit where unresolvable here, or under a unit gauge, whose factors need
    the derivation; a build off its branch is refused); rules with `refused` set are skipped."""
    found = []
    if writes:
        found.append(f"numeric constants {sorted(path for path, *_ in writes)}")
    if factored := sorted({traced.free_uses[op.output.name] for op in traced.reached.free_scales
                           if op.output.name in traced.free_uses}):
        found.append(f"factors {factored}")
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


class SetAt(float):
    """A marker's value with the ratios it was derived at (`Traced.set_multipliers`, the generated `set_multipliers`).
    Kept in the table of values, keyed by marker name as it is, so whatever saves and restores the values restores
    this. Equality and hash are the float's: they ignore the ratios."""
    ratios: Mapping[str, float]

    def __new__(cls, value: float, ratios: Mapping[str, float]):
        new = super().__new__(cls, value)
        new.ratios = dict(ratios)
        return new


def _unset_markers(traced, ratios, values: Mapping[str, float]) -> str:
    """What `Traced.set_multipliers` has not done for the reached `multiplier` markers at ``ratios``, among the table
    ``values``: unset, set without ratios (a plain value), or at other ratios (stale); empty where nothing."""
    reached = [name for name in traced.multiplier_names if name in traced.reached.tensors]
    unset = [name for name in reached if name not in values]
    bare = [name for name in reached if name in values and not hasattr(values[name], "ratios")]
    stale = {name: values[name].ratios for name in reached if name in values and hasattr(values[name], "ratios")
             and any(ratios.get(axis) != r for axis, r in values[name].ratios.items())}
    found = []
    if unset:
        found.append(f"markers {unset} are unset")
    if bare:
        found.append(f"markers {bare} were set without ratios")
    if stale:
        found.append(f"markers {sorted(stale)} were set at ratios {stale}, not {dict(ratios)}")
    return "; ".join(found)


def _multipliers(traced, model, rules, scale, ratios, spec: Multipliers, init_law, confirmed) -> dict:
    """The plan's multiplier sections, every factor checked before any is rendered."""
    factors = dict(spec.factors)
    markers = [name for name in traced.multiplier_names if name in traced.reached.tensors]
    if missing := [op.output.name for op in traced.reached.free_scales if op.output.name not in factors]:
        raise ValueError(f"the model has multiplier markers or free modules' uses {missing}: pass the derivation's "
                         "factors")
    if unknown := [name for name in factors if name not in traced.multiplier_names and name not in traced.free_uses]:
        raise ValueError(f"derived factors {unknown} name no marker or free module's use of the traced graph")
    if factors:     # a constant factor too: the row it feeds may cross a floor (`require_factor_branch`)
        if spec.branches is None:
            raise ValueError("derived factors are checked against their crossovers: pass branches=factor_branches(d)")
        require_factor_branch(spec.branches, list(factors), ratios, confirmed)
    return {"parameter_multipliers": MappingProxyType(traced.parameter_multipliers(
                model, rules, ratios, spec.derivation, spec.seq_len, init_law, confirmed)),
            "multipliers": MappingProxyType({name: moved(factors[name], ratios, name) for name in markers}),
            "factors": MappingProxyType(free_factors(traced, model, {
                name: moved(factor, ratios, name) for name, factor in factors.items()
                if name not in traced.multiplier_names}))}


def free_factors(traced, model, values: Mapping[str, float]) -> dict[str, float]:
    """``values`` (free use's graph tensor -> its factor) by the free modules of ``model`` whose outputs a hook scales
    (`Traced.free_paths`); refused where one module's uses differ in factor."""
    found: dict[str, dict[str, float]] = {}
    paths = traced.free_paths(model)
    for name, value in values.items():
        for path in paths[name]:
            found.setdefault(path, {})[name] = value
    if differ := {module: uses for module, uses in found.items() if len(set(uses.values())) > 1}:
        raise FrontendError(f"free modules {sorted(differ)} each serve uses whose derived factors differ ({differ}): "
                            "one factor on the module's output cannot carry them")
    return {module: next(iter(uses.values())) for module, uses in found.items()}


def _owners(traced, model, rules, plan: dict, premises, spec: Multipliers | None) -> dict[str, tuple[str, ...]]:
    """Coefficient owners of each torch parameter (original name), marker and free module (its uses' factors, of
    ``spec``) the plan renders, checked against ``premises`` and the rules' own."""
    owners, trainable = {}, {}
    for name, p in parameters(model).items():
        if (engine := traced.engine_name(name)) in traced.graph.params:   # else no coefficient (a frozen zero bias)
            owners[name], trainable[engine] = engine, p.requires_grad
    factored = {name: (name,) for name in plan.get("multipliers") or {}}
    paths = traced.free_paths(model)
    for name in spec.factors if spec is not None else ():
        for module in paths.get(name, ()):
            factored[module] = (*factored.get(module, ()), name)
    if missing := sorted({*owners.values(), *(name for uses in factored.values() for name in uses)} - premises.keys()):
        raise ValueError(f"coefficients {missing} have no premises: pass the derivation's `coefficient_premises`")
    if shared := sorted(name for name in owners.keys() & factored.keys()
                        if any(premises[owners[name]] != premises[use] for use in factored[name])):
        raise ValueError(f"factors {shared} are named as torch parameters with other premises")
    if differ := [name for name, grad in trainable.items()
                  if rule_for(rules, name, grad).qualified_by != premises[name]]:
        raise ValueError(f"the rules of {differ} carry other premises than the given ones: pass the "
                         "`coefficient_premises` of the derivation they render")
    return {name: (owner,) for name, owner in owners.items()} | factored
