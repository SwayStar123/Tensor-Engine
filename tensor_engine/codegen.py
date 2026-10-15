"""Codegen: the engine's rules for one concrete model, rendered as a standalone Python file (done P3.19, docs/done.md).

`generate` evaluates, for a traced model (`frontend.Traced`) at a given width / depths, everything the engine would do
to it at run time:
  * the init of every parameter (`Traced.init_`);
  * the derived multipliers: marker multipliers as `Traced.set_multipliers` sets them, and the derived factors of the
    ``free`` modules (`frontend.trace(free=...)`, `Derivation.factors`), applied to each module's output;
  * the optimizer param groups (`Traced.param_groups`, optionally with the weight decay rule).
`Generated.source()` is a Python module that does the same with plain torch, so a training script needs no engine
import:

    from tensor_engine.codegen import generate
    code = generate(traced, model, rules, width=1024, base_lr=3e-3, base_eps=1e-8, factors=derivation.factors)
    code.write("mup_rules.py")

    # in the training script
    import mup_rules
    mup_rules.init_(model)                      # = traced.init_(model, rules, 1024)
    groups = mup_rules.param_groups(model)       # = traced.param_groups(model, rules, 1024, 3e-3, 1e-8)
    mup_rules.apply_multipliers(model)           # gauge multipliers and free-module factors
    opt = torch.optim.AdamW(groups)

The values are the engine's, computed once at generation. The generated file reproduces `Traced.init_` (the same
torch RNG calls in the same order, so the same tensors) and `Traced.param_groups` (the same groups, in the same order)
exactly. Only plain torch optimizers' groups are emitted: parameters whose rule says its update is not a plain
per-parameter step (`Rule.plain_step`: a sphere, Muon, a preconditioner) are refused, since their update config is an
engine object (`EngineOptimizer`) and stays with the engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import torch.nn as nn

from .exponents import Mono
from .frontend import original_parameter_name
from .parameterize import Rule
from .sde import Undetermined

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
    for name, kind, value in INIT:
        p = params[name]
        if kind == "zero":
            p.zero_()
        elif kind == "const":
            p.fill_(value)
        else:
            p.normal_(0.0, value)


def param_groups(model):
    """One param group per trainable parameter, for a torch optimizer."""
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

    ``init``: (torch parameter name, kind, value) in `named_parameters` order; kind "zero", "const" (fill with value)
    or "normal" (std value). ``multipliers``: marker name -> value (`frontend.multiplier`). ``factors``: free module
    name -> its derived multiplier (`frontend.trace(free=...)`), applied to the module's output.
    ``parameter_multipliers`` maps each torch parameter use to its gauge multiplier. ``groups`` has one dict per
    param group (its torch parameter ``name`` and scalar hyperparameters)."""
    init: tuple[tuple[str, str, float], ...]
    multipliers: dict[str, float] = field(default_factory=dict)
    factors: dict[str, float] = field(default_factory=dict)
    parameter_multipliers: dict[str, float] = field(default_factory=dict)
    numeric_constants: dict[str, dict] = field(default_factory=dict)
    groups: tuple[dict, ...] = ()
    note: str = ""

    def source(self) -> str:
        """A standalone Python module (imports torch only) applying this setup."""
        def block(items):
            return "".join(f"    {item!r},\n" for item in items)

        title = "Generated by tensor_engine.codegen" + (f": {self.note}" if self.note else "")
        data = ("# (torch parameter name, kind, value): kind 'zero', 'const' (fill) or 'normal' (std)\n"
                f"INIT = [\n{block(self.init)}]\n\n"
                "# multiplier markers -> value\n"
                f"MULTIPLIERS = {dict(sorted(self.multipliers.items()))!r}\n\n"
                "# free module -> derived multiplier of its output\n"
                f"FACTORS = {dict(sorted(self.factors.items()))!r}\n\n"
                "# torch parameter use -> gauge multiplier\n"
                f"PARAMETER_MULTIPLIERS = {dict(sorted(self.parameter_multipliers.items()))!r}\n\n"
                "# numeric op constants for the user module to apply\n"
                f"NUMERIC_CONSTANTS = {dict(sorted(self.numeric_constants.items()))!r}\n\n"
                f"GROUPS = [\n{block(self.groups)}]\n")
        return _HEADER.format(title=title) + data + _RUNTIME

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.source(), encoding="utf-8", newline="\n")
        return path

    def load(self) -> dict:
        """The generated module's namespace (executed in isolation), e.g. to check it against the engine."""
        namespace: dict = {"__name__": "tensor_engine_codegen_generated"}
        exec(compile(self.source(), "<codegen>", "exec"), namespace)
        return namespace


def generate(traced, model: nn.Module, rules: Mapping[str, Rule], width: float | Mapping[str, float], base_lr: float,
             base_eps: float | None = None, depths: Mapping[str, float] | None = None,
             factors: Mapping[str, Mono] | None = None, base_weight_decay: float | None = None,
             numeric_scales: Mapping[tuple[str, str], tuple[Mono, str]] | None = None) -> Generated:
    """Evaluate the engine's setup of ``model`` (built at ``width`` / ``depths``) for a traced module ``traced``
    (`frontend.trace`), as `Traced.init_`, `Traced.set_multipliers` and `Traced.param_groups` would apply it.
    ``factors``: the derivation's factors (`Derivation.factors`), needed when the model has multiplier markers or free
    modules. ``base_weight_decay``: also give each group a weight decay, the base value times the rule's
    (`Rule.weight_decay`; PyTorch-coupled, as torch.optim.AdamW uses it).

    Args:
        traced: :class:`frontend.Traced` bridge for ``model``.
        model: Module built at the requested width and depths.
        rules: Rendered rules corresponding to ``traced.graph``.
        width: Target width, or values for all width-like axes.
        base_lr: User-chosen O(1) learning-rate constant.
        base_eps: Optional O(1) optimizer damping constant.
        depths: Optional target block counts keyed by depth axis.
        factors: Derived free and marker multipliers.
        base_weight_decay: Optional O(1) coupled-decay constant.

    Returns:
        A :class:`Generated` standalone source artifact.

    Assumptions:
        The model matches the trace and the rules; generated optimizer groups express
        only plain entrywise steps. A sphere or matrix transform raises ``ValueError``
        rather than being approximated or skipped.
    """
    undetermined = [(name, coefficient, value.reason) for name, rule in rules.items()
                    for coefficient in ("lr", "eps", "weight_decay")
                    if isinstance((value := getattr(rule, coefficient)), Undetermined)]
    if undetermined:
        name, coefficient, reason = undetermined[0]
        raise ValueError(f"{name}: {coefficient} is undetermined: {reason}")
    unsupported = [name for name, rule in rules.items() if rule.lr is not None and not rule.plain_step]
    if unsupported:
        raise ValueError(f"codegen supports only plain per-group lr/eps/weight_decay optimizers, but {unsupported} "
                         "are updated by an engine transform or sphere: use EngineOptimizer")
    ratios = traced.ratios(width, depths)
    init = traced.init_plan(model, rules, width, depths)

    factors = dict(factors or {})
    missing = [name for name in traced.multiplier_names if name not in factors]
    if missing:
        raise ValueError(f"the model has multiplier markers {missing}: pass the derivation's factors")
    missing = [name for name in traced.free_modules if name not in factors]
    if missing:
        raise ValueError(f"the model has free modules {missing}: pass the derivation's factors")
    marker_ratios = traced.ratios(width)                   # as Traced.set_multipliers evaluates them
    multipliers = {name: factors[name].value(marker_ratios) for name in traced.multiplier_names}
    modules = dict(model.named_modules())
    free = {}
    for name, factor in factors.items():
        if name in traced.multiplier_names:
            continue
        if name not in modules:
            raise ValueError(f"derived factor {name!r} names no module of the model: codegen applies factors to modules")
        free[name] = factor.value(ratios)

    groups = [{k: v for k, v in group.items() if k != "params"}
              for group in traced.param_groups(model, rules, width, base_lr, base_eps, depths,
                                               base_weight_decay=base_weight_decay)]

    note = f"width {width}" + (f", depths {dict(depths)}" if depths else "")
    parameter_multipliers = {}
    for stored_name, _ in model.named_parameters(remove_duplicate=False):
        name = original_parameter_name(stored_name)
        engine_name = traced.engine_name(name)
        value = rules[engine_name].multiplier.value(ratios)
        if value == 1:
            continue
        if traced.graph.params.get(engine_name) is not None and traced.graph.params[engine_name].pretrained:
            raise ValueError(f"{name}: pretrained checkpoint parameters require a unit multiplier, got {value}")
        if engine_name in traced.constant_parameter_maps:
            raise ValueError(f"{name}: a value-changing map of a parameter requires a unit multiplier, got {value}")
        parameter_multipliers[name] = value
    ops = {op.output.name: op for op in traced.graph.ops}
    numeric_constants = {}
    for (output, attribute), (scale, reason) in (numeric_scales or {}).items():
        if output not in ops or attribute not in ops[output].attrs:
            raise ValueError(f"derived numeric constant {output}.{attribute} names no op attribute in the trace")
        numeric_constants[f"{output}.{attribute}"] = {
            "value": ops[output].attrs[attribute] * scale.value(ratios),
            "scale": str(scale),
            "reason": reason,
        }
    return Generated(init=tuple(init), multipliers=multipliers, factors=free,
                     parameter_multipliers=parameter_multipliers, numeric_constants=numeric_constants,
                     groups=tuple(groups), note=note)
