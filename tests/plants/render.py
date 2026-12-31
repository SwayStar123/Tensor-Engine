"""Planted faults of the renderers' guards: a wrong, missing or undetermined rule is refused, never rendered."""
from __future__ import annotations

import functools
import json
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, SGD, Mono, derive_for, export_rules, load_rules, parameterize
from tensor_engine import solve
from tensor_engine.calculus import Chain, Elementwise
from tensor_engine.codegen import generate
from tensor_engine.decay_reading import DecayReading, DecayRun, run_record
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.frontend import multiplier, trace
from tensor_engine.model_zoo.models import mlp, slow_stream
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import (MultiplierFree, UnitInit, coefficient_premises, factor_branches,
                                             optimizer_refusal, refusal, unit_rules)
from tensor_engine.rules_data import LINKS, _load_verification, base_gains
from tensor_engine.sde import HYBRID_LIMIT, TrainingScale, clock_bound_record, filter_record
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.verification import Level, failed
from tests.plants import Plant
from tests.test_batch_duration import ranged
from tests.test_codegen import TOKENS as GPT_TOKENS, MarkerGPT
from tests.test_frontend_refusals import TOKENS, _Stacked
from tests.test_rules_data import _premised_export
from tests.test_step_positions import TRAINER, _runtime_build

FIXED_MEMORY = Chain(Elementwise(memory_class="fixed"))
# a skewed response below sqrt(duration): lr, eps and weight decay have no scalar transfer rule (`Undetermined`)
SKEWED = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration", innovations=None)
HORIZON = Chain(Elementwise())
COUPLED = Chain(Elementwise(), gradient_coupled_l2=True, coupled_decay=0.01)


def _parameter_read(failed):
    d = _adam()[0]
    if failed:
        failure = solve.Violation("h1", "backward", "invalid reading", Mono.of(width=1))
        d = replace(d, unsound={("param", "W_in"): (failure,)})
    return solve.parameter_read(None, d, "W_in")


def _contract_input(matrix):
    from tensor_engine import provenance
    graph = mlp()
    return provenance._contract_input(graph.tensors["W_in" if matrix else "b_in"].producer)


def _falling_eps(fault):
    """Suppress the support transfer only: identical invalid gradient, executable only under the mutant."""
    from unittest.mock import patch
    from tensor_engine import Assumptions, GradientScale, SHAMPOO2, validate
    from tensor_engine.parameterization import rule_for

    d = derive_for(mlp(1, act="tanh", biases=False), SHAMPOO2, Assumptions(gradient_scale=GradientScale.INIT))
    if fault:
        s = d.scales["W_in"]
        d = validate.reading(d, d.scales | {"W_in": replace(s, mu=s.mu + Mono.of(width=1))})
        with patch.object(solve, "parameter_read", lambda d, at, name, owner=None: at.params.get(name)):
            mutant = parameterize(d, SHAMPOO2)
            assert not mutant["W_in"].refused
    return rule_for(parameterize(d, SHAMPOO2), "W_in", trainable=True)


@functools.cache
def _adam():
    d = derive_for(mlp(biases=False), ADAM)
    return d, parameterize(d, ADAM)


@functools.cache
def _undetermined():
    return parameterize(derive_for(mlp(biases=False), FIXED_MEMORY), FIXED_MEMORY, training=SKEWED)


def _groups(rules, optimizer=None, stock=None, betas=(0.9, 0.99)):
    """W_h1's groups: a torch.optim class's (default), or `EngineOptimizer`'s under ``optimizer``."""
    return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, rules, {"width": 1, "batch": 1, "tokens": 1},
                        1.0, 1e-8, base_betas=betas, optimizer=optimizer,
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
    """Groups of W_h1 whose rule carries the moving-beta step bound decided at betas (0.9, 0.85) and eps 1e-8 (its
    clocks 1 - beta = batch / tokens)."""
    graph, rule = _ranged(HORIZON)
    bound = {"decided": (clock_bound_record((0.9, 0.85)),)}
    rule = replace(rule, **(bound | (rule_change or {})))
    call = {"ratios": {"width": 2, "batch": 2, "tokens": 1}, "base_eps": 1e-8, "base_betas": (0.9, 0.85),
            "optimizer": HORIZON, "graph": graph} | change
    return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule}, call.pop("ratios"), 0.1,
                        **call)


def _decay_motion(base_weight_decay, declared=True, lr=.1, *, stock=True):
    opt = Chain(Elementwise(), decoupled_decay=declared)
    graph, rule = _ranged(opt)
    return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                        {"width": 2, "batch": 16, "tokens": 4096}, lr, stock=stock, optimizer=opt, graph=graph,
                        base_eps=1e-8, base_weight_decay=base_weight_decay, base_betas=(0.9, 0.99))


def _execute_motion(resume, *, coupled=False, **edit):
    groups = _coupled(.01) if coupled else _decay_motion(None, False, stock=False)
    if resume:
        opt = EngineOptimizer(groups)
        state = opt.state_dict()
        state["param_groups"][0].update(edit)
        opt.load_state_dict(state)
    else:
        groups[0].update(edit)
        EngineOptimizer(groups)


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
    "hybrid with zero eps": ({"assumes": (HYBRID_LIMIT,)}, {"base_eps": 0.0}, ValueError),
    "unbound zero beta": ({"decided": ()}, {"base_betas": (0.0, 0.9)}, ValueError),
    "filter at another base": ({"decided": (filter_record((0.5, 0.9)),)}, {}, ValueError),
    "no beta1 clock": ({"one_minus_beta1": None}, {}, DerivationError),
    "a rendered beta below 0": ({}, {"ratios": {"width": 2, "batch": 20, "tokens": 1}}, DerivationError),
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
)


@functools.cache
def premised_json() -> str:
    """An MLP's export whose parameters carry premises (`tests.test_rules_data._premised_export`)."""
    with pytest.MonkeyPatch.context() as patch:
        return json.dumps(_premised_export(patch))


LIMIT = {"output": "p", "growth": {"kind": "mono", "exponents": {"width": "1"}},
         "reason": "planted excluded ray"}
SCALE = {"op": "fc1", "attribute": "scale", "expression": {"kind": "mono", "exponents": {}}, "reason": "planted"}
# a malformed field of the export (data, fc1.weight's entry) -> refused on load
LOAD_FAULTS = (
    lambda data, p: data.update(schema_version=-1),
    lambda data, p: data.update(ray_limits=[LIMIT]),
    lambda data, p: data["factors"].update({"plant": {"expression": {"kind": "mono", "exponents": {}},
        "premises": [p["premises"][0] | {"name": "excluded rule directions", "irreducible": None}]}}),
    lambda data, p: p.update(unit="no"),
    lambda data, p: p["entries"].pop("lr"),
    lambda data, p: p["premises"][0].update(statement="other"),
    lambda data, p: p["rests_on"][0].update(convention=True),
    lambda data, p: data["derivation_rests_on"][0].update(convention=True),
    lambda data, p: data["derivation_conventions"].append(data["derivation_rests_on"][0]),
    lambda data, p: p.update(status="bogus"),
    lambda data, p: p["entries"]["init_std"].pop("premises"),
    lambda data, p: p["entries"]["init_std"].update(premises=["other"]),
    lambda data, p: p["entries"].update(lr={"status": "undetermined", "reason": "", "depends_on": []}),
    lambda data, p: p["entries"].update(lr={"status": "undetermined", "reason": "r", "depends_on": [],
                                            "matched_horizon": 1}),
    lambda data, p: p["entries"].update(lr={"status": "undetermined", "reason": "r", "depends_on": [],
                                            "matched_horizon": "1/0"}),
    lambda data, p: p["entries"].update(multiplier={"status": "not_applicable"}),
    lambda data, p: p["entries"]["lr"].pop("level"),
    lambda data, p: p["exposure"]["constant"].update(denominator=0),
    lambda data, p: p["exposure"]["constant"].update(numerator=-1),
    lambda data, p: p.update(step_positions="seq"),
    lambda data, p: p.pop("step_positions"),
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
    lambda data, p: data["factors"].update({"plant": {"expression": {"kind": "mono", "exponents": {}},
                                                      "premises": []}}),     # determined, its crossovers missing
)


def _loaded(damage=lambda data, p: None):
    data = json.loads(premised_json())
    damage(data, data["parameters"]["fc1.weight"])
    return load_rules(data)


def _limit(entry):
    from tensor_engine.rules_data import _load_ray_limit
    return _load_ray_limit(entry)


def _mixed_gauges():
    d, rules = _adam()
    return {**rules, "W_out": parameterize(d, ADAM, gauge=UnitInit())["W_out"]}


def _gains(drop: str | None):
    graph = mlp(biases=False)
    return base_gains(graph, {dim.name: 8 for dim in graph.dims.values() if dim.name != drop})


def _verification(level: str, undetermined: bool = False, **found):
    """A coefficient's loaded verification at ``level`` with the links ``found`` (each a list of names)."""
    links = {link: [] for link in LINKS} | found
    return _load_verification(level, links, "fc1.weight", undetermined=undetermined)


PLANTS = {
    "tensor_engine.contract:require_motion": (
        Plant(fault=lambda: _decay_motion(.1, lr=0.), clean=lambda: _decay_motion(.1), raises=ValueError),
        Plant(fault=lambda: _decay_motion(.1, False), clean=lambda: _decay_motion(None, False), raises=ValueError),
        Plant(fault=lambda: _decay_motion(None), clean=lambda: _decay_motion(.1), raises=ValueError),
        Plant(fault=lambda: _execute_motion(False, weight_decay=.1), clean=lambda: _execute_motion(False),
              raises=ValueError),
        Plant(fault=lambda: _execute_motion(True, lr=0.), clean=lambda: _execute_motion(True), raises=ValueError),
        *(Plant(fault=lambda resume=resume: _execute_motion(resume, coupled=True, weight_decay=0.),
                clean=lambda resume=resume: _execute_motion(resume, coupled=True), raises=ValueError)
          for resume in (False, True))),
    "tensor_engine.torch_bridge:param_groups": (
        Plant(fault=lambda: _coupled(0.02), clean=lambda: _coupled(0.01), raises=ValueError),
        Plant(fault=_mixed, clean=_generated, raises=UnsupportedMeasurementError),
        Plant(fault=lambda: _groups(_adam()[1], stock=False), clean=lambda: _groups(_adam()[1]), raises=ValueError),
        *(Plant(fault=lambda rule=rule, call=call: _clocked(rule, **call), clean=_clocked, raises=error)
          for rule, call, error in GROUP_FAULTS.values()),
        Plant(fault=lambda: _runtime_build(3)[1](TRAINER), clean=lambda: _runtime_build(12)[1](TRAINER),
              raises=DerivationError),
        Plant(fault=lambda: _run_chosen(base_steps=None), clean=_run_chosen, raises=ValueError),
        Plant(fault=lambda: _run_chosen(None), clean=_run_chosen, raises=DerivationError),
        Plant(fault=lambda: _groups(_adam()[1], SGD), clean=lambda: _groups(_adam()[1], ADAM), raises=ValueError),
        Plant(fault=lambda: _groups(_adam()[1], ADAM, betas=(0.9, 0.0)), clean=lambda: _groups(_adam()[1], ADAM),
              raises=DerivationError)),
    "tensor_engine.torch_bridge:param_groups.<locals>.read": Plant(
        fault=lambda: _groups(_undetermined()), clean=lambda: _groups(_adam()[1]), raises=DerivationError),
    "tensor_engine.solve:parameter_read": Plant(lambda: _parameter_read(True), lambda: _parameter_read(False),
                                                 raises=solve.InvalidState),
    "tensor_engine.provenance:_contract_input": Plant(lambda: _contract_input(False), lambda: _contract_input(True),
                                                       raises=DerivationError),
    "tensor_engine.parameterization:rule_for": (
        Plant(lambda: _falling_eps(True), lambda: _falling_eps(False), raises=DerivationError),
        Plant(fault=lambda: _groups({name: r for name, r in _adam()[1].items() if name != "W_h1"}),
              clean=lambda: _groups(_adam()[1]), raises=DerivationError),
        Plant(fault=lambda: _groups({name: replace(r, refused=("not derived",)) if name == "W_h1" else r
                                     for name, r in _adam()[1].items()}),
              clean=lambda: _groups(_adam()[1]), raises=DerivationError)),
    "tensor_engine.parameterization:refusal": Plant(
        fault=lambda: refusal(solve.evaluate(*slow_stream(-5), unsettled=True), ADAM),
        clean=lambda: refusal(_adam()[0], ADAM)),
    "tensor_engine.parameterization:optimizer_refusal": Plant(
        fault=lambda: optimizer_refusal(_adam()[0], SGD), clean=lambda: optimizer_refusal(_adam()[0], ADAM)),
    "tensor_engine.parameterization:unit_rules": Plant(
        fault=lambda: unit_rules(_mixed_gauges()),
        clean=lambda: unit_rules(parameterize(_adam()[0], ADAM, gauge=UnitInit())), raises=ValueError),
    "tensor_engine.rules_data:export_rules": tuple(Plant(fault=fault, clean=_exported, raises=ValueError)
                                                   for fault in EXPORT_FAULTS),
    "tensor_engine.rules_data:load_rules": tuple(
        Plant(fault=lambda damage=damage: _loaded(damage), clean=_loaded, raises=ValueError) for damage in LOAD_FAULTS),
    "tensor_engine.rules_data:_load_ray_limit": Plant(
        fault=lambda: _limit(LIMIT | {"reason": ""}), clean=lambda: _limit(LIMIT), raises=ValueError),
    "tensor_engine.rules_data:_load_verification": (
        Plant(fault=lambda: _verification("conformance-failed", misses=["planted miss"]),
              clean=lambda: _verification("proved"), fired=lambda v: v.level is Level.CONFORMANCE_FAILED,
              silent=lambda v: v.level is Level.PROVED),
        *(Plant(fault=fault, clean=lambda: _verification("proved"), raises=ValueError) for fault in (
            lambda: _load_verification("proved", {link: [] for link in LINKS[1:]}, "fc1.weight"),
            lambda: _verification("bogus"),
            lambda: _verification("proved", misses=["planted miss"]),
            lambda: _verification("proved", undetermined=True)))),
    "tensor_engine.rules_data:base_gains": Plant(
        fault=lambda: _gains("hidden"), clean=lambda: _gains(None), raises=ValueError),
}
