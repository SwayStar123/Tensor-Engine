"""Codegen: the engine's rules for one concrete model, rendered as a standalone Python file (done P3.19, docs/done.md).

`generate` computes a traced model's `setup_plan.SetupPlan` at a target scale (its init, the marker multipliers, the
parameter multipliers with the ``free`` factors in them, the parameter shapes, the numeric op constants and the param
groups) and `Generated.source()` renders it with `setup_runtime`'s own source, the code `frontend.Traced` runs, so a
training script imports the engine only where its model marks multipliers:

    from tensor_engine.codegen import generate
    code = generate(traced, model, rules, scale={"width": 1024}, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                    reference=traced.bases, factors=derivation.factors, branches=factor_branches(derivation),
                    premises=coefficient_premises(derivation), optimizer=ADAM)
    code.write("mup_rules.py")

    # in the training script
    import mup_rules
    mup_rules.apply_multipliers(model)          # gauge multipliers, free factors and marker values
    mup_rules.init_(model)                      # = traced.init_(model, rules, {"width": 1024})
    opt = mup_rules.optimizer(model)            # the torch.optim class that executes the update, on its groups

Only updates a `torch.optim` class executes exactly are emitted (`Rule.stock`: SGD's heavy ball without decoupled decay,
Adam's per-entry step as AdamW); any other (a sphere, Muon, Lion, a preconditioner) stays with `EngineOptimizer`.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import torch.nn as nn

from .assumptions import MAXIMALITY_UNCHECKED, Stated
from .exponents import Envelope, Mono
from .init_law import InitLaw
from .parameterization import Rule
from .primitives.route import Run
from . import setup_runtime
from .setup_plan import Groups, Multipliers, setup_plan

_HEADER = '''"""{title}.

Applies the engine's init, multipliers and optimizer param groups; imports the engine only to scope `multiplier`
markers' values (`apply_multipliers`).
Regenerate instead of editing."""
'''

_BINDINGS = '''

_init, _groups, _apply = init_, param_groups, apply_multipliers


def _require_applied(model):
    require_applied(model, PARAMETER_MULTIPLIERS, MULTIPLIERS, NUMERIC_WRITES)


def init_(model):
    """Re-initialise fresh parameters; pretrained checkpoint parameters are omitted."""
    _require_applied(model)
    _init(model, INIT, SHAPES)


def param_groups(model):
    """One param group per trainable parameter, for STOCK_OPTIMIZER."""
    _require_applied(model)
    return _groups(model, GROUPS, SHAPES)


def optimizer(model):
    """The torch.optim class that executes the engine's update, on the param groups."""
    if STOCK_OPTIMIZER is None:
        raise ValueError("no parameter is trained: there is no optimizer to build")
    return getattr(torch.optim, STOCK_OPTIMIZER)(param_groups(model))


def apply_multipliers(model):
    """Apply parameter multipliers, write the numeric constants and scope the marker values to the model's forward,
    once, before init_/param_groups (which refuse a model without them where there are any)."""
    def apply():
        _apply(model, SHAPES, PARAMETER_MULTIPLIERS, NUMERIC_WRITES, MULTIPLIERS)
    if MULTIPLIERS:     # read by the engine's `multiplier`, which the model imports, so scoped by the engine
        from tensor_engine.markers import scope_markers
        scope_markers(model, apply)
    else:
        apply()
'''


@dataclass(frozen=True)
class Generated:
    """A model's engine-derived setup as plain values: its `setup_plan.SetupPlan`'s sections (``init``, ``multipliers``,
    ``factors``, ``parameter_multipliers``, ``shapes``, ``numeric_constants``, ``writes``, ``groups``, ``qualified_by``,
    ``verification``, ``issues``, ``stated``: the last not part of the generated file) and ``stock``, the `torch.optim`
    class that executes every group's update (`Rule.stock`)."""
    init: tuple[tuple[str, str, float | tuple[float, int, int]], ...]
    stock: str | None
    shapes: dict[str, tuple[int, ...]]
    multipliers: dict[str, float] = field(default_factory=dict)
    factors: dict[str, float] = field(default_factory=dict)
    parameter_multipliers: dict[str, float] = field(default_factory=dict)
    numeric_constants: dict[str, dict] = field(default_factory=dict)
    writes: tuple[tuple[str, str, float, float], ...] = ()
    groups: tuple[dict, ...] = ()
    qualified_by: dict[str, tuple[str, ...]] = field(default_factory=dict)
    verification: dict[str, dict[str, str]] = field(default_factory=dict)
    issues: tuple[str, ...] = ()
    note: str = ""
    stated: tuple[Stated, ...] = ()

    def source(self) -> str:
        """A standalone Python module (imports torch; `tensor_engine.markers` only to scope `multiplier` markers)
        applying this setup with `setup_runtime`'s code."""
        def block(items):
            return "".join(f"    {item!r},\n" for item in items)

        title = "Generated by tensor_engine.codegen" + (f": {self.note}" if self.note else "")
        data = ("\n\n# (torch parameter name, kind, value): kind 'zero', 'const' (fill), 'rescaled' (the module's "
                "tensor scaled to RMS value), 'normal' or 'uniform' (std) or 'orthogonal' ((std, members, rows): each "
                "member matrix orthogonal at entry RMS std)\n"
                f"INIT = [\n{block(self.init)}]\n\n"
                "# torch parameter -> its stored shape at this scale (every step refuses a model without these)\n"
                f"SHAPES = {dict(sorted(self.shapes.items()))!r}\n\n"
                "# multiplier markers -> value\n"
                f"MULTIPLIERS = {dict(sorted(self.multipliers.items()))!r}\n\n"
                "# free factor -> its value, a factor of its tied use's multiplier below\n"
                f"FACTORS = {dict(sorted(self.factors.items()))!r}\n\n"
                "# torch parameter use -> gauge multiplier (times its free factor)\n"
                f"PARAMETER_MULTIPLIERS = {dict(sorted(self.parameter_multipliers.items()))!r}\n\n"
                "# numeric op constants: value at this scale, derived scale, the forward's own law\n"
                f"NUMERIC_CONSTANTS = {dict(sorted(self.numeric_constants.items()))!r}\n\n"
                "# (module path, attribute, traced value, value) of each constant apply_multipliers writes\n"
                f"NUMERIC_WRITES = [\n{block(self.writes)}]\n\n"
                "# the torch.optim class that executes the engine's update on GROUPS\n"
                f"STOCK_OPTIMIZER = {self.stock!r}\n\n"
                f"GROUPS = [\n{block(self.groups)}]\n\n"
                f"# torch parameter, marker or free module -> premises qualifying its coefficients above\n"
                f"# ({MAXIMALITY_UNCHECKED})\n"
                f"QUALIFIED_BY = {dict(sorted(self.qualified_by.items()))!r}\n\n"
                "# torch parameter, marker or free module -> the verification level of its init std and multiplier, or "
                "factor (a group's 'verification': its step's)\n"
                f"VERIFICATION = {dict(sorted(self.verification.items()))!r}\n\n"
                "# the derivation's unresolved issues every coefficient above rests on (its level 'stated')\n"
                f"ISSUES = [\n{block(self.issues)}]\n")
        return _HEADER.format(title=title) + inspect.getsource(setup_runtime) + data + _BINDINGS

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.source(), encoding="utf-8", newline="\n")
        return path

    def load(self) -> dict:
        """The generated module's namespace (executed in isolation), e.g. to check it against the engine."""
        namespace: dict = {"__name__": "tensor_engine_codegen_generated"}
        exec(compile(self.source(), "<codegen>", "exec"), namespace)
        return namespace


def generate(traced, model: nn.Module, rules: Mapping[str, Rule], scale: Mapping[str, float],
             base_lr: float | Mapping[str, float], base_eps: float | Mapping[str, float] | None = None,
             factors: Mapping[str, Mono | Envelope] | None = None,
             base_weight_decay: float | Mapping[str, float | None] | None = None, *, reference: Mapping[str, float],
             base_betas: tuple[float, float] | Mapping[str, tuple[float, float]], base_steps: float | Run | None = None,
             init_law: InitLaw | str = InitLaw.GAUSSIAN,
             premises: Mapping[str, tuple[Stated, ...]], branches=None, derivation=None,
             seq_len: int | None = None, confirmed: frozenset[str] = frozenset(),
             reference_confirmed: frozenset[str] = frozenset(), optimizer=None) -> Generated:
    """Render a traced model's `setup_plan.SetupPlan` at one shape. ``reference`` and the base values (each one value or
    one per engine name): as `Traced.param_groups`'s; ``init_law``: as `Traced.init_`'s. ``premises``: the derivation's
    `parameterization.coefficient_premises` (or `rules_data.LoadedRules.premises`), read for every coefficient
    rendered. ``branches``: ``factors``' derivation's `parameterization.factor_branches`, checked at ``scale``.
    ``derivation``, with ``seq_len``: for a unit gauge's rules, what its op constants are computed from
    (`Traced.parameter_multipliers`). ``confirmed``, ``reference_confirmed``: as `Traced.param_groups` reads them.
    ``optimizer``: the rules' engine descriptor, whose torch.optim class each rule's must be (`calculus.stock_class`);
    without it, the rules' own (`Rule.stock`, validated where they are loaded).
    The numeric op constants the forward holds at their traced values are written by the generated
    ``apply_multipliers`` (`SetupPlan.writes`)."""
    plan = setup_plan(traced, model, rules, scale, init_law=init_law, confirmed=confirmed, init=True,
                      multipliers=Multipliers(dict(factors or {}), branches, derivation, seq_len),
                      groups=Groups(base_lr, base_betas, reference, base_eps, optimizer, base_weight_decay, base_steps,
                                    reference_confirmed, stock=True), premises=premises)
    return Generated(init=plan.init, shapes=dict(plan.shapes), stock=plan.groups[0]["stock"] if plan.groups else None,
                     multipliers=dict(plan.multipliers), factors=dict(plan.factors),
                     parameter_multipliers=dict(plan.parameter_multipliers),
                     numeric_constants={name: dict(c) for name, c in plan.numeric_constants.items()},
                     writes=plan.writes,
                     groups=tuple(dict(group) for group in plan.groups), qualified_by=dict(plan.qualified_by),
                     verification={name: dict(levels) for name, levels in plan.verification.items()},
                     issues=plan.issues, note=f"scale {dict(scale)}", stated=plan.stated)
