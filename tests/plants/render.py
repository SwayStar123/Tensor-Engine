"""Planted faults of the renderers' guards: a wrong, missing or undetermined rule is refused, never rendered."""
from __future__ import annotations

import functools
import json
from unittest import mock
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, SGD, Mono, derive_for, export_rules, load_rules, parameterize
from tensor_engine import parameterization, solve
from tensor_engine.assumptions import Decided, Decision
from tensor_engine.calculus import Chain, Elementwise
from tensor_engine.codegen import generate
from tensor_engine.decay_reading import DecayReading, DecayRun, run_record
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.frontend import multiplier, trace
from tensor_engine.model_zoo.models import mlp, slow_stream
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import (PROBED_MULTIPLIERS, MultiplierFree, UnitInit, bind_gauge, check_probed,
                                            coefficient_premises, factor_branches, refusal, unit_rules)
from tensor_engine.rules_data import (PART, _load_part, _load_verification, _require_charged, _require_exists,
                                      base_gains)
from tensor_engine.sde import TrainingScale, horizon_bound_record
from tensor_engine.torch_bridge import param_groups
from tensor_engine.verification import Level, Part, Verification, failed
from tests.plants import Plant, guards
from tests.test_batch_duration import ranged
from tests.test_codegen import TOKENS as GPT_TOKENS, MarkerGPT
from tests.test_frontend_refusals import TOKENS, _Stacked
from tests.test_rules_data import _premised_export

FIXED_MEMORY = Chain(Elementwise(memory_class="fixed"))
# a skewed response below sqrt(duration): lr, eps and weight decay have no scalar transfer rule (`Undetermined`)
SKEWED = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration", innovations=None)
HORIZON = Chain(Elementwise())
COUPLED = Chain(Elementwise(), gradient_coupled_l2=True, coupled_decay=0.01)


class _Subclassed(MultiplierFree):
    """A gauge class not identical to a probed one, holding its multiplier unchanged."""


def _stateful() -> MultiplierFree:
    gauge = MultiplierFree()
    gauge.unit = True        # instance state shadowing the class's
    return gauge


def _probed_with(attribute: str, value):
    """`check_probed` of a `MultiplierFree` whose class has ``attribute`` set to ``value`` (restored after)."""
    with mock.patch.object(MultiplierFree, attribute, value):
        return check_probed(MultiplierFree())


def _probed_with_one():
    """`check_probed` of a `MultiplierFree` whose multiplier's global `ONE` is rebound to an equal value (restored)."""
    with mock.patch.object(parameterization, "ONE", Mono()):
        return check_probed(MultiplierFree())


def _probed_with_code():
    """`check_probed` of a `MultiplierFree` whose recorded multiplier's code is replaced (restored after)."""
    function = PROBED_MULTIPLIERS[MultiplierFree]
    code = function.__code__
    function.__code__ = (lambda self, r: Mono.of(width=-1)).__code__
    try:
        return check_probed(MultiplierFree())
    finally:
        function.__code__ = code


@functools.cache
def _adam():
    d = derive_for(mlp(biases=False), ADAM)
    return d, parameterize(d, ADAM)


@functools.cache
def _undetermined():
    return parameterize(derive_for(mlp(biases=False), FIXED_MEMORY), FIXED_MEMORY, training=SKEWED)


def _groups(rules, optimizer=None, stock=None):
    """W_h1's groups: a torch.optim class's (default), or `EngineOptimizer`'s under ``optimizer``."""
    return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, rules, {"width": 1, "batch": 1, "tokens": 1},
                        1.0, 1e-8, base_betas=(0.9, 0.99), optimizer=optimizer,
                        graph=None if optimizer is None else mlp(biases=False),
                        stock=optimizer is None if stock is None else stock)


RUN = DecayRun(1e-2, 0.1, 40)


def _run_chosen(reading=DecayReading.HORIZON, base_steps=RUN.steps):
    """Groups of W_h1 whose decay reading ``RUN`` chose (`run_record`), at base lr, decay and ``base_steps``."""
    rule = replace(_adam()[1]["W_h1"], decided=(run_record(RUN),), decay_reading=reading)
    return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                        {"width": 1, "batch": 1, "tokens": 1}, RUN.lr, 1e-8, base_betas=(0.9, 0.99),
                        base_weight_decay=RUN.weight_decay, base_steps=base_steps, stock=True)


@functools.cache
def _ranged(optimizer):
    """W_h1's rule under ``optimizer`` on a batch / duration range."""
    graph = mlp(biases=False)
    return graph, parameterize(derive_for(graph, optimizer), optimizer, training=ranged(Mono.of(tokens="-1/2")))["W_h1"]


def _clocked(rule_change: dict | None = None, **change):
    """Groups of W_h1 whose rule carries the moving-beta horizon bound decided at betas (0.9, 0.85) and eps 1e-8 (its
    clocks 1 - beta = batch / tokens)."""
    graph, rule = _ranged(HORIZON)
    rule = replace(rule, decided=(horizon_bound_record((0.9, 0.85), 1e-8),), **(rule_change or {}))
    call = {"ratios": {"width": 2, "batch": 2, "tokens": 1}, "base_eps": 1e-8, "base_betas": (0.9, 0.85),
            "optimizer": HORIZON, "graph": graph} | change
    return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule}, call.pop("ratios"), 0.1,
                        **call)


def _coupled(base_weight_decay: float):
    graph, rule = _ranged(COUPLED)
    return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                        {"width": 2, "batch": 16, "tokens": 4096}, 0.1, optimizer=COUPLED, graph=graph,
                        base_eps=1e-8, base_weight_decay=base_weight_decay, base_betas=(0.9, 0.99))


# a param_groups fault: (rule change, call change, what it raises)
GROUP_FAULTS = {
    "an optimizer descriptor without the graph": ({}, {"graph": None}, ValueError),
    "rules without an optimizer contract": ({"contract": None}, {}, ValueError),
    "one base beta": ({}, {"base_betas": (0.9,)}, ValueError),
    "no base eps for a rule scaling it": ({}, {"base_eps": None}, ValueError),
    "betas other than the bound's": ({}, {"base_betas": (0.9, 0.8)}, ValueError),
    "no beta1 clock": ({"one_minus_beta1": None}, {}, DerivationError),
    "a rendered beta below 0": ({}, {"ratios": {"width": 2, "batch": 20, "tokens": 1}}, DerivationError),
    "a fixed beta1 under the horizon bound": ({"one_minus_beta1": Mono()}, {}, DerivationError),
    "a rendered beta below 1/2": ({}, {"ratios": {"width": 2, "batch": 4, "tokens": 1}}, DerivationError),
}


@functools.cache
def _marked():
    """A one-layer tied GPT with a multiplier marker on its logits and its lm_head free (derived factors)."""
    traced = trace(lambda width: MarkerGPT(width, n_layer=1, tied=True), GPT_TOKENS, (32, 64), {"idx": "BT"},
                   free={"lm_head": ("width",)}, check=False, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


def _generated(optimizer=ADAM, training=None, rules=None, **change):
    traced, d, marked = _marked()
    rules = rules or marked
    if optimizer is not ADAM or training is not None:
        rules = parameterize(derive_for(traced.graph, optimizer), optimizer, training=training)
    call = {"factors": d.factors, "premises": coefficient_premises(d), "branches": factor_branches(d),
            "derivation": d} | change
    return generate(traced, MarkerGPT(32, n_layer=1, tied=True), rules, {"width": 32}, 1e-3, 1e-8,
                    base_betas=(0.9, 0.99), reference=traced.bases, **call)


def _mixed():
    """Codegen of rules two of whose groups need different torch.optim classes (one rendered for SGD)."""
    traced, d, rules = _marked()
    sgd = parameterize(derive_for(traced.graph, SGD), SGD)
    return _generated(rules={**rules, "wte.weight": sgd["wte.weight"]})


class _AliasMarked(_Stacked):
    """A stack whose output marker is named as its second block's weight, a torch name the engine reads as the first
    block's."""
    def forward(self, x):
        return multiplier(super().forward(x), "blocks.1.fc.weight")


@functools.cache
def _alias_marked():
    traced = trace(_AliasMarked, TOKENS, (8, 16), {"x": "BTF"}, stacks={"blocks": "depth"}, check=False)
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


def _alias_generated(factor_premises: tuple = ()):
    """At depth 2, ``factor_premises`` added to the marker's own."""
    traced, d, rules = _alias_marked()
    premises = coefficient_premises(d)
    premises["blocks.1.fc.weight"] += factor_premises
    return generate(traced, _AliasMarked(8, 2), rules, {"width": 8, "depth": 2}, 1e-3, 1e-8, factors=d.factors,
                    premises=premises, base_betas=(0.9, 0.99), reference=traced.bases,
                    branches=factor_branches(d), derivation=d)


def _exported(change=lambda rules: rules, gauge=MultiplierFree()):
    d, _ = _adam()
    return export_rules(d, change(parameterize(d, ADAM, gauge)), optimizer=ADAM, base_sizes={"width": 32}, gauge=gauge)


def _with(rules, name, **change):
    return {**rules, name: replace(rules[name], **change)}


EXPORT_FAULTS = (
    lambda: _exported(lambda rules: _with(rules, "W_h1", lr=rules["W_h1"].lr + Mono.of(width=-1))),
    # a miss recorded without its level lowered (`verification.failed` lowers it)
    lambda: _exported(lambda rules: _with(rules, "W_h1", verification={
        c: replace(v, misses=(*v.misses, "planted miss")) for c, v in rules["W_h1"].verification.items()})),
    lambda: _exported(gauge=UnitInit()),
    # a miss applied to one rule only: the factors' verification is no longer one
    lambda: _exported(lambda rules: rules | failed({"W_h1": rules["W_h1"]}, ["planted miss"])),
    # a contract dropped or substituted (`Rule.contract` is no part of a rule's equality)
    lambda: _exported(lambda rules: _with(rules, "W_h1", contract=None)),
    lambda: _exported(lambda rules: _with(rules, "W_h1", contract=replace(rules["W_h1"].contract, update=(
        *rules["W_h1"].contract.update, "planted item")))),
    # an update identity substituted (no part of a rule's equality)
    lambda: _exported(lambda rules: _with(rules, "W_h1", update_identity=("planted", False))),
)


@functools.cache
def premised_json() -> str:
    """An MLP's export whose parameters carry premises (`tests.test_rules_data._premised_export`)."""
    with pytest.MonkeyPatch.context() as patch:
        return json.dumps(_premised_export(patch))


SCALE = {"op": "fc1", "attribute": "scale", "expression": {"kind": "mono", "exponents": {}}, "reason": "planted"}
# a malformed field of the export (data, fc1.weight's entry) -> refused on load
LOAD_FAULTS = (
    lambda data, p: data.update(schema_version=-1),
    lambda data, p: p.update(unit="no"),
    lambda data, p: p["entries"].pop("lr"),
    lambda data, p: p["premises"][0].update(statement="other"),
    lambda data, p: p.update(status="bogus"),
    lambda data, p: p["entries"]["init_std"].pop("premises"),
    lambda data, p: p["entries"]["init_std"].update(premises=["other"]),
    lambda data, p: p["entries"].update(lr={"status": "undetermined", "reason": "", "depends_on": [], "moves": []}),
    lambda data, p: p["entries"].update(multiplier={"status": "not_applicable"}),
    lambda data, p: p["entries"]["lr"].pop("level"),
    lambda data, p: p["exposure"]["constant"].update(denominator=0),
    lambda data, p: p["exposure"]["constant"].update(numerator=-1),
    lambda data, p: p["role"].update(key=[]),
    lambda data, p: p["role"].update(gates=[1]),
    lambda data, p: p["role"].update(gates=["ghost"]),
    lambda data, p: p["diagnostics"].update(memory_class=3),
    lambda data, p: p["diagnostics"].update(corrector_status="bogus"),
    lambda data, p: p["diagnostics"].update(offset_certificate_status="bogus"),
    lambda data, p: data.update(numeric_scales=[SCALE, SCALE]),
    lambda data, p: data.update(numeric_scales=[SCALE | {"reason": ""}]),
    lambda data, p: data.update(derivation_decided={}),
    lambda data, p: data.update(diagnostics="unlisted"),
    lambda data, p: data["factors"].update({"fc1.weight": {"expression": {"kind": "mono", "exponents": {}},
                                                           "premises": []}}),
    lambda data, p: data.update(base_gains={"fc1": 1.0}),
    lambda data, p: p["entries"]["lr"]["value"]["stated"].append("ghost assumption"),
    lambda data, p: _unverified(data),
    # a factor whose value part is not the derivation's existence part
    lambda data, p: data["factors"].update({"f": {"expression": {"kind": "mono", "exponents": {}}, "premises": [],
                                                  "level": "stated", "value": EMPTY,
                                                  "verification": {"misses": []}}}),
)


def _unverified(data):
    """``data`` with its existence part and every value part emptied and each level raised to match."""
    data["exists"] = EMPTY
    for parameter in data["parameters"].values():
        for entry in parameter["entries"].values():
            if "value" in entry:
                entry.update(value=EMPTY, level="proved")


def _loaded(damage=lambda data, p: None):
    data = json.loads(premised_json())
    damage(data, data["parameters"]["fc1.weight"])
    return load_rules(data)


def _mixed_gauges():
    d, rules = _adam()
    return {**rules, "W_out": parameterize(d, ADAM, gauge=UnitInit())["W_out"]}


def _gains(drop: str | None):
    graph = mlp(biases=False)
    return base_gains(graph, {dim.name: 8 for dim in graph.dims.values() if dim.name != drop})


EMPTY = dict.fromkeys(PART, [])
FAILED = Decided("planted obligation", Decision.FAILED, "not derived")
OPEN = Part(stated=("a",), issues=("planted obligation failed: not derived", "d"))     # `_require_exists`' clean part


def _verification(level: str, undetermined: bool = False, misses=(), **value):
    """A coefficient's loaded verification at ``level`` with ``misses`` and the value links ``value`` (each a list of
    names), its existence resting on nothing."""
    return _load_verification(level, {"misses": list(misses)}, EMPTY | value, Part(), "fc1.weight",
                              undetermined=undetermined)


def _charged(rests_on=("a",), solve=Part(stated=("lp",)), value=("a",)):
    """`_require_charged` of a parameter resting on ``rests_on`` whose one coefficient's value part names ``value``."""
    return _require_charged("fc1.weight", set(rests_on), solve, [Verification(Level.STATED, Part(stated=value), solve)])


PLANTS = {
    "tensor_engine.torch_bridge:param_groups": (
        Plant(fault=lambda: _coupled(0.02), clean=lambda: _coupled(0.01), raises=ValueError),
        Plant(fault=_mixed, clean=_generated, raises=UnsupportedMeasurementError),
        Plant(fault=lambda: _groups(_adam()[1], stock=False), clean=lambda: _groups(_adam()[1]), raises=ValueError),
        *(Plant(fault=lambda rule=rule, call=call: _clocked(rule, **call), clean=_clocked, raises=error)
          for rule, call, error in GROUP_FAULTS.values()),
        Plant(fault=lambda: _run_chosen(base_steps=None), clean=_run_chosen, raises=ValueError),
        Plant(fault=lambda: _run_chosen(None), clean=_run_chosen, raises=DerivationError),
        Plant(fault=lambda: _groups(_adam()[1], SGD), clean=lambda: _groups(_adam()[1], ADAM), raises=ValueError)),
    "tensor_engine.torch_bridge:param_groups.<locals>.read": Plant(
        fault=lambda: _groups(_undetermined()), clean=lambda: _groups(_adam()[1]), raises=DerivationError),
    "tensor_engine.parameterization:rule_for": (
        Plant(fault=lambda: _groups({name: r for name, r in _adam()[1].items() if name != "W_h1"}),
              clean=lambda: _groups(_adam()[1]), raises=DerivationError),
        Plant(fault=lambda: _groups({name: replace(r, refused=("not derived",)) if name == "W_h1" else r
                                     for name, r in _adam()[1].items()}),
              clean=lambda: _groups(_adam()[1]), raises=DerivationError)),
    # a binding passed where a gauge goes: nothing vouches for it
    "tensor_engine.parameterization:bind_gauge": guards(bind_gauge, (MultiplierFree(),),
                                                        [(bind_gauge(MultiplierFree()),)], raises=TypeError),
    "tensor_engine.parameterization:check_probed": tuple(
        Plant(fault=fault, clean=lambda: check_probed(MultiplierFree()), fired=lambda found: found is None,
              silent=lambda found: found is MultiplierFree)
        for fault in (lambda: check_probed(_Subclassed()), lambda: check_probed(_stateful()),
                      lambda: _probed_with("__getattribute__", lambda self, name: object.__getattribute__(self, name)),
                      lambda: _probed_with("multiplier", lambda self, r: Mono.of(width=-1)), _probed_with_code,
                      _probed_with_one)),
    "tensor_engine.parameterization:refusal": Plant(
        fault=lambda: refusal(solve.evaluate(*slow_stream(-5), unsettled=True), ADAM),
        clean=lambda: refusal(_adam()[0], ADAM)),
    "tensor_engine.parameterization:unit_rules": Plant(
        fault=lambda: unit_rules(_mixed_gauges()),
        clean=lambda: unit_rules(parameterize(_adam()[0], ADAM, gauge=UnitInit())), raises=ValueError),
    "tensor_engine.rules_data:export_rules": tuple(Plant(fault=fault, clean=_exported, raises=ValueError)
                                                   for fault in EXPORT_FAULTS),
    "tensor_engine.rules_data:load_rules": tuple(
        Plant(fault=lambda damage=damage: _loaded(damage), clean=_loaded, raises=ValueError) for damage in LOAD_FAULTS),
    "tensor_engine.rules_data:_load_verification": (
        Plant(fault=lambda: _verification("conformance-failed", misses=["planted miss"]),
              clean=lambda: _verification("proved"), fired=lambda v: v.level is Level.CONFORMANCE_FAILED,
              silent=lambda v: v.level is Level.PROVED),
        *(Plant(fault=fault, clean=lambda: _verification("proved"), raises=ValueError) for fault in (
            lambda: _load_verification("proved", {}, EMPTY, Part(), "fc1.weight"),
            lambda: _verification("proved", stated=["an assumption"]),
            lambda: _verification("bogus"),
            lambda: _verification("proved", misses=["planted miss"]),
            lambda: _verification("proved", undetermined=True)))),
    "tensor_engine.rules_data:_load_part": guards(_load_part, (EMPTY, "exists"), (
        (EMPTY | {"stated": "a"}, "exists"), ({"stated": []}, "exists"), (None, "exists"))),
    "tensor_engine.rules_data:_require_charged": tuple(Plant(fault, _charged, raises=ValueError) for fault in (
        lambda: _charged(value=()), lambda: _charged(value=("a", "elsewhere")))),
    "tensor_engine.rules_data:_require_exists": guards(_require_exists, (OPEN, {"a"}, (FAILED,), ("d",)), (
        (replace(OPEN, stated=("a", "b")), {"a"}, (FAILED,), ("d",)), (Part(stated=("a",)), {"a"}, (FAILED,), ("d",)),
        (replace(OPEN, issues=(*OPEN.issues, "made up")), {"a"}, (FAILED,), ("d",)))),
    "tensor_engine.rules_data:base_gains": Plant(
        fault=lambda: _gains("hidden"), clean=lambda: _gains(None), raises=ValueError),
}
