"""One model's setup at one scale as plain values (`SetupPlan`), computed by `setup_plan` from a trace, its rules and
the target build. `frontend.Traced`'s setup steps and `codegen` both apply it with `setup_runtime`."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Callable, Mapping

import torch.nn as nn

from . import certified
from .assumptions import Stated
from .calculus import Optimizer
from .errors import FrontendError
from .evidence import Evidence
from .exponents import Envelope, Mono, joint, moved
from .init_law import InitLaw, plan_stated, stated
from .parameterization import (Rule, qualified_stated, require_factor_branch, rule_for, unit_stated,
                               unreached_stated)
from .primitives import of
from .primitives.route import Run
from .setup_runtime import parameters
from .solve import Derivation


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
    base_lr: float
    base_betas: tuple[float, float]
    reference: Mapping[str, float]
    base_eps: float | None = None
    optimizer: Optimizer | None = None
    base_weight_decay: float | None = None
    base_steps: float | Run | tuple[float, float] | None = None
    reference_confirmed: Evidence | None = None
    stock: bool = False         # a torch.optim class's groups (`torch_bridge.param_groups`)
    moving: Callable = joint    # how each coefficient is rendered at the ratios (`torch_bridge.param_groups`)


@dataclass(frozen=True)
class SetupPlan:
    """``init``: (original parameter name, kind, value) per fresh parameter, in `setup_runtime.parameters` order; kind
    "zero", "const" (fill), "rescaled" (the module's tensor scaled to RMS value), "normal" or "uniform" (std) or
    "orthogonal" ((std, members, rows), `setup_runtime.orthogonal_`). ``parameter_multipliers``: original parameter name
    -> its use's non-unit multiplier. ``multipliers``: marker -> value (`frontend.multiplier`). ``factors``: free module
    -> its output's derived factor. ``numeric_constants``: op attribute -> its value at the target, its derived scale,
    the forward's own law (`Traced.numeric_laws`) and why (`Primitive.numeric_scales`); ``writes``: (module path,
    attribute, traced value, value) of each one the forward holds at its traced value, which setup writes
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
               init_law: InitLaw | str = InitLaw.GAUSSIAN, confirmed: Evidence | None = None, init: bool = False,
               multipliers: Multipliers | None = None, groups: Groups | None = None,
               premises: Mapping[str, tuple[Stated, ...]] | None = None) -> SetupPlan:
    """The plan of ``model`` (a `Traced`'s module built at ``scale``, checked first) under ``rules``: the init
    (``init``), the multipliers (``multipliers``), the param groups (``groups``) and, always, the numeric constants.
    ``premises``: the derivation's `parameterization.coefficient_premises`, checked against the rules and read for
    ``qualified_by``. ``init_law``: as `Traced.init_` takes it; ``confirmed``: `parameterization.crossings`."""
    _, ratios = traced._check_built_at(model, scale, frozenset())    # every section is for the traced model at scale
    reached = traced.reached
    constants, written = {}, {}
    for op in reached.ops:
        for attribute, (factor, reason) in of(op).numeric_scales(op, reached).items():
            key = f"{op.output.name}.{attribute}"
            if (law := traced.numeric_laws.get((op.output.name, attribute))) is None:
                raise FrontendError(f"{key}: the derivation scales it, but the trace read no law for it: declare it in "
                                    f"its primitive's `numeric_args`")
            forward = Mono.from_dict(law)       # the forward's own, over the probes
            constants[key] = MappingProxyType({
                "value": moved(factor, ratios, key, op.attrs[attribute]), "traced": op.attrs[attribute],
                "scale": str(factor), "law": str(forward), "reason": reason})
            if certified.product_is_one([(Fraction(ratios[a]), e) for a, e in (forward + -factor).powers]):
                continue            # the forward holds the derived value here (exactly)
            if law:
                raise FrontendError(f"{key}: the forward computes it as {Mono.from_dict(law)} of the scale, where the "
                                    f"derivation scales it as {factor} ({reason})")
            written[(op.output.name, attribute)] = constants[key]["value"]
    plan = {"numeric_constants": MappingProxyType(constants),
            "writes": traced.numeric_writes(model, written) if written else ()}
    told = ()
    if init:
        ops, admitted = traced._init_plan(model, rules, scale, init_law, confirmed)
        plan["init"] = tuple(ops)
        told = (stated(init_law, traced.graph) + plan_stated(plan["init"]) + unreached_stated(rules)
                + qualified_stated(rules) + unit_stated(rules) + admitted)
    if multipliers is not None:
        sections, admitted = _multipliers(traced, model, rules, scale, ratios, multipliers, init_law, confirmed)
        plan.update(sections)
        told += admitted
    if groups is not None:
        rendered, admitted = traced._groups(model, rules, scale, groups, confirmed)
        plan["groups"] = tuple(MappingProxyType({k: v for k, v in group.items() if k != "params"})
                               for group in rendered)
        told += admitted
    if premises is not None:
        owners = _owners(traced, model, rules, plan, premises)
        plan["qualified_by"] = MappingProxyType({
            name: tuple(f"{item.name}: {item.statement}" for item in premises[owner])
            for name, owner in owners.items() if premises[owner]})
        told += tuple(s for owner in owners.values() for s in premises[owner] if s not in told)
    return SetupPlan(**plan, stated=tuple(dict.fromkeys(told)))


def _multipliers(traced, model, rules, scale, ratios, spec: Multipliers, init_law, confirmed) -> tuple[dict, tuple]:
    """The plan's multiplier sections, every factor checked before any is rendered, and what the multipliers and
    factors admitted past a branch's end rest on (`parameterization.require_branch`, `require_factor_branch`; a unit
    multiplier's or an unrendered factor's too: conservative, as each is checked)."""
    reached = traced.reached.tensors
    factors = dict(spec.factors)
    markers = [name for name in traced.multiplier_names if name in reached]
    missing = [name for name in (*markers, *traced.free_modules) if name in reached and name not in factors]
    if missing:
        raise ValueError(f"the model has multiplier markers or free modules {missing}: pass the derivation's factors")
    modules = dict(model.named_modules(remove_duplicate=False))
    if unknown := [name for name in factors if name not in traced.multiplier_names and name not in modules]:
        raise ValueError(f"derived factors {unknown} name no module of the model")
    factored = ()
    if factors:     # a constant factor too: the row it feeds may cross a floor (`require_factor_branch`)
        if spec.branches is None:
            raise ValueError("derived factors are checked against their crossovers: pass branches=factor_branches(d)")
        factored = require_factor_branch(spec.branches, list(factors), ratios, confirmed,
                                         build=traced._build(model, ratios))
    used, admitted = traced._parameter_multipliers(model, rules, ratios, spec.derivation, spec.seq_len, init_law,
                                                   confirmed)
    return {"parameter_multipliers": MappingProxyType(used),
            "multipliers": MappingProxyType({name: moved(factors[name], ratios, name) for name in markers}),
            "factors": MappingProxyType({name: moved(factor, ratios, name) for name, factor in factors.items()
                                         if name not in traced.multiplier_names})}, admitted + factored


def _owners(traced, model, rules, plan: dict, premises) -> dict[str, str]:
    """Coefficient owner of each torch parameter (original name), marker and free module the plan renders, checked
    against ``premises`` and the rules' own."""
    owners, trainable = {}, {}
    for name, p in parameters(model).items():
        if (engine := traced.engine_name(name)) in traced.graph.params:   # else no coefficient (a frozen zero bias)
            owners[name], trainable[engine] = engine, p.requires_grad
    factored = {*(plan.get("multipliers") or {}), *(plan.get("factors") or {})}
    if missing := sorted({*owners.values(), *factored} - premises.keys()):
        raise ValueError(f"coefficients {missing} have no premises: pass the derivation's `coefficient_premises`")
    if shared := sorted(name for name in owners.keys() & factored if premises[owners[name]] != premises[name]):
        raise ValueError(f"factors {shared} are named as torch parameters with other premises")
    if differ := [name for name, grad in trainable.items()
                  if rule_for(rules, name, grad).qualified_by != premises[name]]:
        raise ValueError(f"the rules of {differ} carry other premises than the given ones: pass the "
                         "`coefficient_premises` of the derivation they render")
    return owners | {name: name for name in factored}
