"""Planted faults of the setup path: the runtime (`setup_runtime`), its plan (`setup_plan`), Traced's refusal of moved
numeric constants, the stock optimizer class, a crossover's axes and a setting read back per build."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine import ADAM, Mono, derive_for, parameterize, trace
from tensor_engine.assumptions import DECAY_EQUILIBRIUM
from tensor_engine.calculus import LION, SGD
from tensor_engine.errors import FrontendError, UnsupportedMeasurementError
from tensor_engine.parameterization import PastCrossover, coefficient_premises
from tensor_engine.read_log import Reads
from tensor_engine.rules_data import _load_stock, _load_update
from tensor_engine.codegen import generate
from tensor_engine.setup_runtime import apply_multipliers, init_, orthogonal_, parameters, require_applied
from tensor_engine.setup_runtime import param_groups as param_groups_of
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_bridge import _stored_counts, param_groups
from tests.plants import Plant, guards
from tests.plants.render import _alias_generated, _generated, _marked
from tests.cached import cache
from tests.setup_cases import CASES, MHC, HeldBlock, derived_case, rules_case, traced_case


def _initialised(value: float):
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(value)
    return init_(model, [("weight", "rescaled", 1.0)], {"weight": (2, 2)})


class _Split(nn.Module):
    """A parametrization with two originals (`right_inverse` returns two tensors)."""

    def forward(self, a, b):
        return a + b

    def right_inverse(self, x):
        return x / 2, x / 2


def _listed(split: bool):
    model = nn.Linear(2, 2)
    if split:
        parametrize.register_parametrization(model, "weight", _Split())
    return parameters(model)


def _applied(case: str):
    """``case``: "twice" (set up once already), "ghost" (a multiplier naming no module), "unread" (no parameter
    attribute of its module), "foreign" (a parametrization of the user's own registered), "conflict" (one attribute by
    two paths at two values), "stale" (a constant to write no longer at its traced value), or "clean"."""
    model = nn.Sequential(nn.Linear(2, 2))
    model.eps = 1.0
    shapes = {"0.weight": (2, 2), "0.bias": (2,)}
    multipliers = {"0.weight": 2.0}
    if case == "twice":
        apply_multipliers(model, shapes, multipliers, (), {})
    if case == "foreign":
        parametrize.register_parametrization(model[0], "weight", nn.Identity())
    if case == "conflict":
        model.add_module("alias", model[0])
        shapes |= {"alias.weight": (2, 2), "alias.bias": (2,)}
        multipliers["alias.weight"] = 3.0
    if case in ("ghost", "unread"):
        multipliers["ghost.weight" if case == "ghost" else "0.ghost"] = 2.0
    return apply_multipliers(model, shapes, multipliers, [("", "eps", 2.0 if case == "stale" else 1.0, 0.5)], {})


def _required(case: str):
    """`require_applied` of a model set up with multiplier 2 on its weight, against a plan with ``case``: "clean" (the
    same), "other" (multiplier 3), "unset" (the plan's multiplier on a model never set up)."""
    model = nn.Linear(2, 2)
    if case != "unset":
        apply_multipliers(model, {"weight": (2, 2), "bias": (2,)}, {"weight": 2.0}, (), {})
    return require_applied(model, {"weight": 3.0 if case == "other" else 2.0}, {}, ())


def _replanned(change: str = ""):
    """`Traced.param_groups` of the MLP case set up with its rules, then grouped with ``change``: "rules" (one rule's
    multiplier off by width^-1), "generated" (set up by a generated file), or none."""
    scale = CASES["mlp"][3]
    traced, d, rules = traced_case("mlp"), derived_case("mlp"), rules_case("mlp")
    model = CASES["mlp"][0](scale)
    if change == "generated":
        generate(traced, model, rules, scale, 1e-3, 1e-8, base_betas=(0.9, 0.99), reference=traced.bases,
                 premises=coefficient_premises(d), optimizer=ADAM).load()["apply_multipliers"](model)
    else:
        traced.apply_multipliers(model, rules, scale)
    if change == "rules":
        name = next(iter(rules))
        rules = rules | {name: replace(rules[name], multiplier=rules[name].multiplier + Mono.of(width=-1))}
    return traced.param_groups(model, rules, scale, 1e-3, 1e-8, base_betas=(0.9, 0.99), reference=traced.bases,
                               stock=True)


def _numeric(name: str = "held", applied: bool = True):
    """Traced setup of an mHC case at depth 3, where the derivation moves its Sinkhorn eps (`setup_cases`); ``applied``:
    its numeric writes applied before the init."""
    scale = {"width": 32, "depth": 3}
    traced, model, rules = traced_case(name), CASES[name][0](scale), rules_case(name)
    if applied:
        traced.apply_multipliers(model, rules, scale)
    return traced.init_(model, rules, scale)


class _RuntimeEps(HeldBlock):
    """Computes its Sinkhorn eps from a weight at run time: no number the trace can read."""

    def mixing_eps(self):
        return self.res.weight.abs().mean() * 0 + self.eps


def _depth_eps(eps, block=HeldBlock):
    """A trace of the mHC stack of ``block``s whose eps is ``eps(width, depth)`` (`setup_cases.MHC`)."""
    build, example, kwargs, _ = CASES["held"]
    return trace(lambda **s: MHC(s["width"], s["depth"], block=block, eps=eps), example, None,
                 kwargs["layouts"], axes=kwargs["axes"])


LAWS = {"derived": lambda width, depth: 1e-6 / depth, "squared": lambda width, depth: 1e-6 / depth ** 2,
        "widthwise": lambda width, depth: 1e-6 * 8 / width, "rounded": lambda width, depth: 1e-6 * (1 / depth)}


@cache
def _forward_law(law: str):
    traced = _depth_eps(LAWS[law])
    return traced, parameterize(derive_for(traced.graph, ADAM), ADAM)


def _law(law: str, depth: int = 3, lawless: bool = False):
    """Setup at ``depth`` (width 32) of a forward computing eps by ``LAWS[law]``, where the derivation asks L^-1 (at
    depth 1 it does not move; a width law does); ``lawless``: a trace that read no law for it."""
    traced, rules = _forward_law(law)
    if lawless:
        traced = replace(traced, numeric_laws={})
    return traced.init_(MHC(32, depth, block=HeldBlock, eps=LAWS[law]), rules, {"width": 32, "depth": depth})


class _Twice(HeldBlock):
    """Two Sinkhorn mixings, both reading the block's ``eps``."""

    def forward(self, X):
        return super().forward(super().forward(X))


class _Shared(HeldBlock):
    """Two Sinkhorn mixings reading one ``eps`` setting: the first as it is, the second times ``share`` (1/L, the
    derived law, so setup does not write it)."""

    def __init__(self, d, n, eps):
        super().__init__(d, n, eps[0])
        self.share = eps[1]

    def forward(self, X):
        return self.mixed(self.mixed(X, self.eps), self.eps * self.share)


class _Branching(HeldBlock):
    """Mixes a second time once its ``eps`` falls below 1e-6: a write changes which constants the forward computes."""

    def forward(self, X):
        mixed = self.mixed(X, self.eps)
        return self.mixed(mixed, self.eps) if self.eps < 1e-6 else mixed


class _Gated(HeldBlock):
    """A second float setting at eps's value, ``gate``, skips the mixing above 1.5e-6: setup's probe of it changes
    the calls, so it is not the setting the eps is read from."""

    def __init__(self, d, n, eps):
        super().__init__(d, n, eps)
        self.gate = eps

    def forward(self, X):
        return X if self.gate > 1.5e-6 else self.mixed(X, self.eps)


class _Normed(HeldBlock):
    """Its ``eps`` setting is also the eps of the RMS norm before its MLP."""

    def normed(self, h):
        return F.rms_norm(h, (h.shape[-1],), eps=self.eps)


class _Shifted(HeldBlock):
    """Its ``eps`` setting is also added to its MLP's input."""

    def normed(self, h):
        return self.ln(h) + self.eps


TWICE = {_Twice: lambda width, depth: 1e-6, _Shared: lambda width, depth: (1e-6, 1 / depth),
         _Branching: lambda width, depth: 1e-6, _Gated: lambda width, depth: 1e-6, _Normed: lambda width, depth: 1e-6,
         _Shifted: lambda width, depth: 1e-6}


@cache
def _twice(block=_Twice):
    return _depth_eps(TWICE[block], block), MHC(32, 3, block=block, eps=TWICE[block])


def _written(second: float | None, block=_Twice):
    """Where setup writes the twice-read eps, the first mixing's at 1e-7 and the second's at ``second`` (None: not
    written)."""
    traced, model = _twice(block)
    ops = [op.output.name for op in traced.graph.ops if op.kind == "sinkhorn"]
    return traced.numeric_writes(model, {(ops[0], "eps"): 1e-7} | ({} if second is None else {(ops[1], "eps"): second}))


def _stock(optimizer, decay=None, edit=None, descriptor=None, loaded=False, coupled=False, identity=True, eps=True,
           contract=True):
    """Stock groups of the MLP under ``optimizer``'s rules, ``edit`` naming another class on each rule; ``loaded``:
    without their update data, as `rules_data.load_rules` gives them; ``coupled``: each marked as adding L2 to the
    gradient; ``identity``: False drops their update identity too (a rule built by hand); ``eps``, ``contract``: False
    drops each rule's."""
    d = derive_for(traced_case("mlp").graph, optimizer)
    traced, scale = traced_case("mlp"), CASES["mlp"][3]
    rules = {name: replace(rule, stock=rule.stock if edit is None else edit, update=None if loaded else rule.update,
                           update_identity=rule.update_identity if identity else None, gradient_coupled_l2=coupled,
                           eps=rule.eps if eps else None, contract=rule.contract if contract else None)
             for name, rule in parameterize(d, optimizer).items()}
    return param_groups(dict(CASES["mlp"][0](scale).named_parameters()), rules, traced.ratios(scale), 1e-2, 1e-8,
                        base_betas=(0.9, 0.99), base_weight_decay=decay, engine_name=traced.engine_name, stock=True,
                        optimizer=descriptor, graph=traced.graph)


def _loaded(stock, eps=Mono(), transform="adam"):
    """A loaded rule naming ``stock``, its update ``transform``'s (on no manifold), with an lr and ``eps``."""
    return _load_stock(stock, "w", False, Mono(), eps, (transform, False))


CROSSOVER = PastCrossover(("lr",), "t", "width", "past", 4.0, "eps-free", Fraction(0),
                          (("width", Fraction(1)), ("depth", Fraction(1))))


class _Held(nn.Module):
    eps = property(lambda self: 1e-5)       # behind a property: no value the read log can hold to its law


def _read_back(module: nn.Module):
    """The base build's reading ``m.eps`` read back in a build holding ``module`` at ``m``."""
    return Reads().value("setting", "m", "eps", 0, [{"m": module}])


NOT_CHECKS = {"tensor_engine.calculus:stock_class": "the torch.optim class executing a step, or None: decides nothing",
              "tensor_engine.calculus:stock_of": "`stock_class` of an update's data: decides nothing"}


def _counted(shape: tuple, sizes: dict | None):
    """A (hidden, hidden) weight's storage counts, stored as ``shape`` and built at ``sizes``."""
    return _stored_counts("W_h1", mlp().params["W_h1"], shape, False, sizes)

PLANTS = {
    "tensor_engine.setup_runtime:init_": guards(_initialised, (1.0,), [(0.0,)]),
    "tensor_engine.setup_runtime:parameters": guards(_listed, (False,), [(True,)]),
    "tensor_engine.setup_runtime:_named": guards(
        lambda shapes: param_groups_of(nn.Linear(2, 2), [{"name": "weight"}], {"bias": (2,)} | shapes),
        ({"weight": (2, 2)},), [({"weight": (2, 2), "ghost": (2,)},), ({"weight": (3, 2)},)]),
    "tensor_engine.setup_runtime:require_applied": guards(_required, ("clean",), [("other",), ("unset",)]),
    "tensor_engine.setup_runtime:orthogonal_": guards(lambda members: orthogonal_(torch.zeros(3, 4), 1.0, members, 1),
                                                      (1,), [(5,)]),
    "tensor_engine.setup_runtime:apply_multipliers": guards(_applied, ("clean",), [("twice",), ("ghost",),
                                                                                    ("unread",), ("foreign",),
                                                                                    ("conflict",), ("stale",)]),
    "tensor_engine.setup_plan:_owners": (
        Plant(lambda: _generated(premises={}), _generated, raises=ValueError),
        Plant(lambda: _generated(premises=coefficient_premises(_marked()[1]) | {"wte.weight": (DECAY_EQUILIBRIUM,)}),
              _generated, raises=ValueError),
        Plant(lambda: _alias_generated((DECAY_EQUILIBRIUM,)), _alias_generated, raises=ValueError)),
    "tensor_engine.setup_plan:setup_plan": (
        *guards(_law, ("derived",), [("squared",), ("widthwise", 1), ("derived", 3, True)], raises=FrontendError),
        Plant(lambda: _numeric("held", applied=False), _numeric, raises=ValueError),
        *guards(_replanned, (), [("rules",), ("generated",)])),
    "tensor_engine.frontend:Traced.numeric_writes": guards(_numeric, ("held",), [("numeric",)], raises=FrontendError)
    + guards(_written, (1e-7,), [(2e-7,), (None, _Shared), (None, _Branching), (None, _Normed), (None, _Shifted)],
             raises=FrontendError),
    "tensor_engine.frontend:_numeric_depths": guards(
        _depth_eps, (lambda width, depth: 1e-6 / depth,),
        [(lambda width, depth: 1e-6 * (1 + depth),), (lambda width, depth: 1e-6 * (2 - depth),),
         (lambda width, depth: 1e-6, _RuntimeEps)], raises=FrontendError),
    "tensor_engine.torch_bridge:_stored_counts": guards(
        _counted, ((4, 4, 1), {"hidden": 4}), [((4, 4, 1), None), ((2, 8, 1), {"hidden": 4})]),
    "tensor_engine.torch_bridge:_stock": guards(
        _stock, (ADAM, 0.1), {(LION,): UnsupportedMeasurementError, (SGD, 0.1): UnsupportedMeasurementError,
                              (ADAM, None, "Adam"): ValueError, (ADAM, None, "SGD", ADAM): ValueError,
                              (ADAM, None, "SGD"): ValueError, (ADAM, None, "Adam", None, True): ValueError,
                              (ADAM, None, None, None, False, True): ValueError,
                              (LION, None, "AdamW", LION): ValueError, (LION, None, "SGD", None, True): ValueError,
                              (ADAM, None, None, None, True, False, False): ValueError,
                              (ADAM, None, None, None, False, False, True, False): ValueError,
                              (ADAM, None, None, None, False, False, True, True, False): ValueError}),
    "tensor_engine.rules_data:_load_update": guards(
        lambda update: _load_update(update, "w"), ({"transform": "adam", "manifold": False},),
        [({"transform": "adam"},), ({"transform": "adam", "manifold": 0},), ("adam",)]),
    "tensor_engine.rules_data:_load_stock": guards(
        _loaded, ("AdamW",), [("Adam",), ("SGD",), ("SGD", None, "lion"), ("SGD", Mono(), "sgd")]),
    "tensor_engine.parameterization:PastCrossover.__post_init__": guards(
        lambda axis: replace(CROSSOVER, axis=axis), ("width",), [("batch",)]),
    "tensor_engine.parameterization:PastCrossover.excludes": guards(CROSSOVER.excludes, ({"width": 8, "depth": 1},),
                                                                     [({"width": 8},)]),
    "tensor_engine.read_log:Reads.value": guards(_read_back, (nn.LayerNorm(4),), [(_Held(),)], raises=FrontendError),
}
