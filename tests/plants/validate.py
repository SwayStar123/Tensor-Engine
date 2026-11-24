"""Plants of `tensor_engine.validate` and `tensor_engine.verification`: a check list's judges on single powered checks,
the producers on a corrupted measurement or a mutated rule, the assumption checks on the models their own tests
refute."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import cache

import pytest

from tensor_engine import ADAM, SGD, derive, derive_for, parameterize, validate, verification
from tensor_engine.assumptions import DataLaw, GradientScale
from tensor_engine.bounds import Bound
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.fused_reference import sdpa
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.validate import (ERROR_RATE, UPPER, Check, ConformanceCase, Deviation, ShippedModel, UserModule,
                                    _checks, bounded_radial_share, compare, conformance, dense_gradient_support,
                                    expect, gate, law_free, misses, module_conformance, norm_eps_dominance, off,
                                    spread_attention, stale, uniform_ids, use_sum_noncancellation)
from tensor_engine.verification import Level, failed, follows, statuses, verified
from tests import test_gradient_checks as gradient, test_norm_eps_dominance as eps, test_uniform_ids as ids
from tests.derivation_grid import BASE
from tests.plants import Plant
from tests.test_conformance import MLP, MLP_KWARGS, MLP_SIZES, _shifted_rule
from tests.test_module_conformance import (EXAMPLE, MODULE_SEEDS, MODULE_SIZES, SDPA_EXAMPLE, BiaslessMLP,
                                           SharedHeadsAttention, _wrong_reference_on_check)
from tests.test_spread_attention_check import Attention, Replayed, _example
from tests.test_use_sum_noncancellation import _module

AT = Check("forward", "h", 0.0, 0.01, 0.01, 8)      # within the allowance, powered
OFF = replace(AT, measured=1.0)                     # a slope off by 1
NOISY = replace(AT, measured=0.0, se=1.0)           # its spread hides a deviation the allowance admits
BELOW = Deviation("forward", "h", UPPER, "a known deviation below the exponent")


def _stale(measured: float) -> list:
    return stale([expect([replace(AT, measured=measured)], [BELOW], "width")], [BELOW], MODULE_SIZES)


def _mlp_fired(checks) -> bool:
    return bool(validate.fired(checks, MLP_SIZES))


@cache
def _mlp_measured():
    """`validate.measure` of `test_conformance`'s MLP width run: (its derivation, rules, data, executed)."""
    kwargs = dict(MLP_KWARGS)
    return validate.measure(M.mlp(), ADAM, "width", kwargs.pop("ratios"), kwargs.pop("base"), {}, step=1, **kwargs)


def _measured(shift: float):
    """`_mlp_measured` with forward h0 measured ``shift`` steeper (a wrong executor): (d, rules, ratios, data,
    executed)."""
    d, rules, data, executed = _mlp_measured()
    data = {r: {**found, ("forward", "h0"): tuple(x * r ** shift for x in found["forward", "h0"])}
            for r, found in data.items()}
    return d, rules, tuple(data), data, executed


def _compared(shift: float) -> list[Check]:
    d, rules, ratios, data, executed = _measured(shift)
    return compare(d.graph, d, "width", ratios, data, rules, step=1, first_step=executed.first_step)


def _fitted(shift: float) -> list[Check]:
    d, rules, ratios, data, executed = _measured(shift)
    return _checks(d.graph, d, rules, "width", ratios, data, GradientScale.TRAINING, executed, step=1)


def _mlp_conformance(mutated: bool) -> list[Check]:
    """`test_conformance`'s MLP width run, act's forward rule raised by width^1/2 with ``mutated``."""
    with pytest.MonkeyPatch.context() as patch:
        if mutated:
            _shifted_rule(patch, PRIMITIVES["act"], "forward", Mono.of(width=Fraction(1, 2)))
        return conformance(M.mlp(), ADAM, "width", **MLP_KWARGS)


def _case_measure(dropped: bool) -> list[Check]:
    """A case's run, the forward h0 measurement dropped at every ratio with ``dropped``."""
    real = validate.measure

    def measure(*args, **kwargs):
        d, rules, data, executed = real(*args, **kwargs)
        for found in data.values():
            found.pop(("forward", "h0"))
        return d, rules, data, executed
    with pytest.MonkeyPatch.context() as patch:
        if dropped:
            patch.setattr(validate, "measure", measure)
        return ConformanceCase(M.mlp, MLP_SIZES, kwargs=tuple(MLP.items())).measure("width", ADAM)


@cache
def _biasless():
    traced = trace(BiaslessMLP, EXAMPLE, (16, 32), {"x": "BF"})
    d = derive(traced.graph)
    return traced, d, parameterize(d, ADAM)


def _module_run(wrong: bool):
    """`test_module_conformance`'s MLP run, ``up.weight``'s init std raised by width with ``wrong``."""
    traced, d, rules = _biasless()
    if wrong:
        rules = {**rules, "up.weight": replace(rules["up.weight"], init_std=rules["up.weight"].init_std
                                               + Mono.of(width=1))}
    return module_conformance(BiaslessMLP, EXAMPLE, traced, d, rules, ADAM, seeds=MODULE_SEEDS)


def _sdpa_run(perturbed: bool):
    """One seed of `SharedHeadsAttention`'s module run, its SDPA reference's value off by 1e-5 with ``perturbed``."""
    traced = trace(SharedHeadsAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    d = derive(traced.graph)

    def wrong(*args, **kwargs):
        out, internals = sdpa(*args, **kwargs)
        return out * (1 + 1e-5), internals
    with pytest.MonkeyPatch.context() as patch:
        if perturbed:
            _wrong_reference_on_check(patch, wrong, 0)
        return module_conformance(SharedHeadsAttention, SDPA_EXAMPLE, traced, d, parameterize(d, ADAM), ADAM, seeds=1)


@cache
def _transformer():
    return ShippedModel(derive_for(M.transformer(), ADAM), ADAM, BASE, {})


@cache
def _attention():
    traced = trace(Attention, _example, (16, 32), {"tokens": "BT"})
    d = derive(traced.graph)
    return UserModule(Attention, _example, traced, d, parameterize(d, ADAM))


def _op(model, name: str):
    """``model``'s op writing ``name``."""
    return next(op for op in model.derivation.graph.ops if op.output.name == name)


@cache
def _sgd_mlp():
    d = derive_for(M.mlp(2), SGD)
    return d, parameterize(d, SGD)


def _credited():
    """`_sgd_mlp` reading only its Lean-credited claims, stating nothing (its rules assuming nothing), unresolved
    nothing: every link proved."""
    d, rules = _sgd_mlp()
    return (replace(d, claims_read=frozenset(filter(verification.credited, d.claims_read)), stated=(),
                    param_stated={}, issues=[]),
            {name: replace(rule, assumes=()) for name, rule in rules.items()})


def _unproved(found) -> bool:
    return any(v.level is not Level.PROVED for per in found.values() for v in per.values())


def _follows(upgraded: bool) -> bool:
    """Whether W_out's verification with a miss applied (``upgraded``: and claimed proved) follows its rendered one."""
    rule = _sgd_mlp()[1]["W_out"]
    rendered = rule.verification
    given = failed({"W_out": rule}, ["param W_out: off"])["W_out"].verification
    if upgraded:
        given = {c: replace(v, level=Level.PROVED) for c, v in given.items()}
    return follows(given, rendered)


PLANTS = {
    "tensor_engine.validate:Check.failure": Plant(lambda: OFF.failure(MODULE_SIZES, ERROR_RATE),
                                                  lambda: AT.failure(MODULE_SIZES, ERROR_RATE)),
    "tensor_engine.validate:gate": Plant(lambda: gate([OFF], MODULE_SIZES), lambda: gate([AT], MODULE_SIZES),
                                         fired=lambda found: found != ([], [])),
    "tensor_engine.validate:off": Plant(lambda: off([NOISY], MODULE_SIZES), lambda: off([AT], MODULE_SIZES)),
    "tensor_engine.validate:misses": Plant(lambda: misses([NOISY], MODULE_SIZES), lambda: misses([AT], MODULE_SIZES)),
    "tensor_engine.validate:fired": Plant(lambda: validate.fired([OFF], MODULE_SIZES),
                                          lambda: validate.fired([AT], MODULE_SIZES)),
    "tensor_engine.validate:expect": (
        Plant(lambda: expect([AT], [replace(BELOW, name="misspelt")], "width"),
              lambda: expect([AT], [BELOW], "width"), raises=ValueError),
        Plant(lambda: expect([replace(AT, bound=Bound(UPPER, "a derived bound"))], [BELOW], "width"),
              lambda: expect([AT], [BELOW], "width"), raises=ValueError)),
    "tensor_engine.validate:stale": Plant(lambda: _stale(0.0), lambda: _stale(-1.0), fired=bool),
    "tensor_engine.validate:ConformanceCase.measure": Plant(lambda: _case_measure(True), lambda: _case_measure(False),
                                                            raises=ValueError),
    "tensor_engine.validate:conformance": Plant(lambda: _mlp_conformance(True), lambda: _mlp_conformance(False),
                                                fired=_mlp_fired, slow=True),
    "tensor_engine.validate:compare": Plant(lambda: _compared(0.5), lambda: _compared(0), fired=_mlp_fired, slow=True),
    "tensor_engine.validate:_checks": Plant(lambda: _fitted(0.5), lambda: _fitted(0), fired=_mlp_fired, slow=True),
    "tensor_engine.validate:module_conformance": Plant(
        lambda: _module_run(True), lambda: _module_run(False),
        fired=lambda result: any(validate.fired(checks, MODULE_SIZES) for checks in result.values())),
    "tensor_engine.validate:_ModuleRecorder.check_reference": Plant(lambda: _sdpa_run(True), lambda: _sdpa_run(False),
                                                                    raises=AssertionError),
    "tensor_engine.validate:law_free": Plant(
        lambda: law_free(_transformer().derivation.graph, _op(_transformer(), "probs0")),
        lambda: law_free(_transformer().derivation.graph, _op(_transformer(), "embed"))),
    "tensor_engine.validate:ShippedModel.undeclared": Plant(
        lambda: _transformer().undeclared(_op(_transformer(), "probs0")),
        lambda: _transformer().undeclared(_op(_transformer(), "embed"))),
    "tensor_engine.validate:UserModule.undeclared": Plant(
        lambda: _attention().undeclared(_op(_attention(), "softmax")),
        lambda: _attention().undeclared(_op(_attention(), "embed.weight"))),
    "tensor_engine.validate:UserModule.surrogate": Plant(lambda: _module("repeated", logits=True).surrogate(),
                                                         lambda: _module("repeated").surrogate()),
    "tensor_engine.validate:norm_eps_dominance": Plant(
        *(lambda e=e: norm_eps_dominance(eps._shipped(eps._norm_mlp("rms", e), eps.NORM_MLP, batch=4, seq=4),
                                         seeds=eps.SEEDS) for e in (1e3, 1e-12))),
    "tensor_engine.validate:dense_gradient_support": Plant(
        lambda: dense_gradient_support(gradient._shipped(gradient.fused_attention_graph(), gradient.FUSED_SIZES),
                                       seeds=gradient.SEEDS),
        lambda: dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP), seeds=gradient.SEEDS)),
    "tensor_engine.validate:bounded_radial_share": Plant(
        *(lambda edit=edit: bounded_radial_share(gradient._shipped(gradient._dense_mlp(radial=True), gradient.MLP,
                                                                   edit=edit), seeds=gradient.SEEDS)
          for edit in (gradient._columns_equal, lambda model: None))),
    "tensor_engine.validate:uniform_ids": Plant(
        lambda: uniform_ids(ids._shipped(DataLaw(tokens=tuple(map(float, ids._zipf_law(BASE["vocab"])))))),
        lambda: uniform_ids(ids._shipped())),
    "tensor_engine.validate:spread_attention": Plant(
        *(lambda factor=factor: spread_attention(Replayed(_transformer().derivation, 0.7, factor=factor, rising=True))
          for factor in (3.0, 1.0))),
    "tensor_engine.validate:use_sum_noncancellation": Plant(lambda: use_sum_noncancellation(_module("alternating")),
                                                            lambda: use_sum_noncancellation(_module("repeated"))),
    "tensor_engine.verification:verified": Plant(lambda: verified(_sgd_mlp()[0]), lambda: verified(_credited()[0]),
                                                 fired=lambda v: v.level is not Level.PROVED),
    "tensor_engine.verification:statuses": Plant(lambda: statuses(*_sgd_mlp(), ()), lambda: statuses(*_credited(), ()),
                                                 fired=_unproved),
    "tensor_engine.verification:follows": Plant(lambda: _follows(True), lambda: _follows(False)),
}
