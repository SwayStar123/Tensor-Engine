"""Plants of `tensor_engine.validate` and `tensor_engine.verification`: a check list's judges on single powered checks,
the producers on a corrupted measurement or a mutated rule, the assumption checks on the models their own tests
refute."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, derive, derive_for, parameterize, validate, verification
from tensor_engine.assumptions import DataLaw, GradientScale
from tensor_engine.bounds import Bound
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.fused_reference import sdpa
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.graph import Graph
from tensor_engine.liveness import Liveness
from tensor_engine.validate import (ERROR_RATE, UPPER, Check, ConformanceCase, Deviation, ShippedModel, UserModule,
                                    _checks, bounded_radial_share, compare, conformance, dense_gradient_support,
                                    expect, gate, law_free, misses, module_conformance, norm_eps_dominance, off,
                                    spread_attention, stale, uniform_ids, use_sum_noncancellation)
from tensor_engine.verification import Level, failed, follows, statuses, verified
from tests import test_gradient_checks as gradient, test_norm_eps_dominance as eps, test_uniform_ids as ids
from tests.derivation_grid import BASE
from tests.plants import Plant
from tests.test_conformance import MLP, MLP_KWARGS, MLP_SIZES, _shifted_rule
from tests.test_module_conformance import (EXAMPLE, MODULE_SEEDS, MODULE_SIZES, SDPA_EXAMPLE, AffineMLP, BiaslessMLP,
                                           ReluStack, SharedHeadsAttention, _wrong_reference_on_check)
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


def _measure(kwargs: dict) -> tuple:
    """`validate.measure` of `test_conformance`'s MLP width run at ``kwargs``: (d, rules, data, executed)."""
    kwargs = dict(kwargs)
    return validate.measure(M.mlp(), ADAM, "width", kwargs.pop("ratios"), kwargs.pop("base"), {}, step=1, **kwargs)


@cache
def _mlp_measured() -> tuple:
    return _measure(MLP_KWARGS)


@cache
def _cheap() -> tuple:
    """The two-seed run: what a guard reads before any slope is gated."""
    return _measure(MLP)


H0 = ("forward", "h0")


def _h0(edit):
    """Data with H0's seeds at the i-th ratio replaced by ``edit(i, r, seeds)`` (None: not measured there)."""
    def edited(data):
        return {r: {k: v for k, v in {**found, H0: edit(i, r, found[H0])}.items() if v is not None}
                for i, (r, found) in enumerate(data.items())}
    return edited


STEEPER = _h0(lambda i, r, v: tuple(x * r ** 0.5 for x in v))       # a slope 1/2 steeper: a wrong executor
# what a broken executor hands `_checks`, and what it raises
BROKEN = ((_h0(lambda i, r, v: None if i == 0 else v), ValueError),                  # not measured at one ratio
          (_h0(lambda i, r, v: v[:1] if i == 0 else v), ValueError),                 # fewer seeds at one ratio
          (_h0(lambda i, r, v: (float("nan"),) * len(v)), UnsupportedMeasurementError),
          (_h0(lambda i, r, v: (0.0,) * len(v)), ValueError),                        # an unpredicted zero RMS
          (_h0(lambda i, r, v: (0.0, *v[1:])), UnsupportedMeasurementError),         # one seed's zero: no log-slope
          (lambda data: {r: {**found, ("grad", "ghost"): found[H0]} for r, found in data.items()}, ValueError))


def _compared(edit=lambda data: data, measured=_mlp_measured, rules: bool = True) -> list[Check]:
    d, rendered, data, executed = measured()
    data = edit(data)
    return compare(d.graph, d, "width", tuple(data), data, rendered if rules else None, step=1,
                   first_step=executed.first_step)


def _fitted(edit=lambda data: data, measured=_mlp_measured) -> list[Check]:
    d, rules, data, executed = measured()
    data = edit(data)
    return _checks(d.graph, d, rules, "width", tuple(data), data, GradientScale.TRAINING, executed, step=1)


def _mlp_conformance(mutated: bool) -> list[Check]:
    """`test_conformance`'s MLP width run, act's forward rule raised by width^1/2 with ``mutated``."""
    with pytest.MonkeyPatch.context() as patch:
        if mutated:
            _shifted_rule(patch, PRIMITIVES["act"], "forward", Mono.of(width=Fraction(1, 2)))
        return conformance(M.mlp(), ADAM, "width", **MLP_KWARGS)


def _case_measure(dropped: bool = False, graph=M.mlp) -> list[Check]:
    """A case's run, the forward h0 measurement dropped at every ratio with ``dropped``."""
    real = validate.measure

    def measure(*args, **kwargs):
        d, rules, data, executed = real(*args, **kwargs)
        for found in data.values():
            found.pop(H0)
        return d, rules, data, executed
    with pytest.MonkeyPatch.context() as patch:
        if dropped:
            patch.setattr(validate, "measure", measure)
        return ConformanceCase(graph, MLP_SIZES, kwargs=tuple(MLP.items())).measure("width", ADAM)


def _bare_loss() -> Graph:
    """A loss on an input: nothing to measure."""
    g = Graph()
    g.loss(g.input("x", g.dim("in", width=1)))
    return g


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


class Identity(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, x):
        return x


def _misused(build=BiaslessMLP, example=EXAMPLE, layout="BF", axes=None, **options):
    """`module_conformance` of ``build`` traced over ``axes`` (None: width 16, 32), one seed, with ``options``."""
    traced = trace(build, example, None if axes is not None else (16, 32), {"x": layout}, axes=axes)
    d = derive(traced.graph)
    return module_conformance(build, example, traced, d, parameterize(d, ADAM), ADAM, **{"seeds": 1, **options})


def _stack_example(model):
    return (torch.randn(2, 4, model.blocks[0].proj.in_features),)


# each misuse a guard of `module_conformance` refuses before (or, unobservable, after) measuring
MISUSES = ((ValueError, lambda: _misused(steps=0)), (ValueError, lambda: _misused(seeds=0)),
           (ValueError, lambda: _misused(lambda: BiaslessMLP(16), axes={})),
           (ValueError, lambda: _misused(Identity, lambda model: (torch.randn(4, model.width),))),
           (ValueError, lambda: _misused(ratios={"bogus": (1, 2, 4)})), (ValueError, lambda: _misused(ratios=(1, 2))),
           (ValueError, lambda: _misused(ratios=(0, 1, 2))), (ValueError, lambda: _misused(ratios=(1, 1.03, 2))),
           (ValueError, lambda: _misused(ReluStack, _stack_example, "BTF", {"width": (8, 16), "depth": (1, 2)},
                                         ratios={"depth": (1, 2, 4)})),
           (UnsupportedMeasurementError, lambda: _misused(AffineMLP)))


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
    """`_sgd_mlp` with every link proved: credited claims only, nothing stated, assumed or unresolved."""
    d, rules = _sgd_mlp()
    return (replace(d, claims_read=frozenset(filter(verification.credited, d.claims_read)), stated=(),
                    param_stated={}, issues=[]),
            {name: replace(rule, assumes=()) for name, rule in rules.items()})


class Silent(ShippedModel):
    """A model whose executions return nothing."""
    def executions(self, ops, seed):
        return {}


def _claims_one_dead(live, key):
    """Liveness claiming a W_in coordinate of a live hidden unit dead (`test_gradient_checks`)."""
    dead = torch.zeros_like(live.params[key])
    dead.view(-1)[-1] = key.startswith("W_in")
    return dead


def _contradicted() -> object:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Liveness, "proved", _claims_one_dead)
        return dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP,
                                                        edit=gradient._zero_hidden_unit), seeds=gradient.SEEDS)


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
    "tensor_engine.validate:ConformanceCase.measure": (
        Plant(lambda: _case_measure(dropped=True), _case_measure, raises=ValueError),
        Plant(lambda: _case_measure(graph=_bare_loss), _case_measure, raises=ValueError)),
    "tensor_engine.validate:conformance": Plant(lambda: _mlp_conformance(True), lambda: _mlp_conformance(False),
                                                fired=_mlp_fired, slow=True),
    "tensor_engine.validate:compare": (
        Plant(lambda: _compared(STEEPER), _compared, fired=_mlp_fired, slow=True),
        Plant(lambda: _compared(measured=_cheap, rules=False), lambda: _compared(measured=_cheap), raises=ValueError)),
    "tensor_engine.validate:_checks": (
        Plant(lambda: _fitted(STEEPER), _fitted, fired=_mlp_fired, slow=True),
        *(Plant(lambda edit=edit: _fitted(edit, _cheap), lambda: _fitted(measured=_cheap), raises=error)
          for edit, error in BROKEN)),
    "tensor_engine.validate:module_conformance": (
        Plant(lambda: _module_run(True), lambda: _module_run(False),
              fired=lambda result: any(validate.fired(checks, MODULE_SIZES) for checks in result.values())),
        *(Plant(misuse, _misused, raises=error) for error, misuse in MISUSES)),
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
    "tensor_engine.validate:norm_eps_dominance": (
        Plant(*(lambda e=e: norm_eps_dominance(eps._shipped(eps._norm_mlp("rms", e), eps.NORM_MLP, batch=4, seq=4),
                                               seeds=eps.SEEDS) for e in (1e3, 1e-12))),
        Plant(lambda: norm_eps_dominance(Silent(eps._shipped(eps._norm_mlp("rms", 1e-12), eps.NORM_MLP).derivation,
                                                ADAM, eps.NORM_MLP, batch=4, seq=4)),
              lambda: norm_eps_dominance(eps._shipped(eps._norm_mlp("rms", 1e-12), eps.NORM_MLP, batch=4, seq=4)),
              raises=ValueError)),
    "tensor_engine.validate:dense_gradient_support": (
        Plant(lambda: dense_gradient_support(gradient._shipped(gradient.fused_attention_graph(), gradient.FUSED_SIZES),
                                             seeds=gradient.SEEDS),
              lambda: dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP),
                                             seeds=gradient.SEEDS)),
        Plant(_contradicted, lambda: dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP,
                                                                              edit=gradient._zero_hidden_unit),
                                                            seeds=gradient.SEEDS), raises=AssertionError)),
    "tensor_engine.validate:bounded_radial_share": Plant(
        *(lambda edit=edit: bounded_radial_share(gradient._shipped(gradient._dense_mlp(radial=True), gradient.MLP,
                                                                   edit=edit), seeds=gradient.SEEDS)
          for edit in (gradient._columns_equal, lambda model: None))),
    "tensor_engine.validate:uniform_ids": (
        Plant(lambda: uniform_ids(ids._shipped(DataLaw(tokens=tuple(map(float, ids._zipf_law(BASE["vocab"])))))),
              lambda: uniform_ids(ids._shipped())),
        Plant(lambda: uniform_ids(ids._shipped(), seeds=0), lambda: uniform_ids(ids._shipped(), seeds=1),
              raises=ValueError)),
    "tensor_engine.validate:spread_attention": (
        Plant(*(lambda factor=factor: spread_attention(Replayed(_transformer().derivation, 0.7, factor=factor,
                                                                rising=True)) for factor in (3.0, 1.0))),
        Plant(*(lambda seeds=seeds: spread_attention(Replayed(_transformer().derivation, 0.7), seeds=seeds)
                for seeds in (1, 2)), raises=ValueError)),
    "tensor_engine.validate:use_sum_noncancellation": (
        Plant(lambda: use_sum_noncancellation(_module("alternating")),
              lambda: use_sum_noncancellation(_module("repeated"))),
        Plant(*(lambda seeds=seeds: use_sum_noncancellation(_module("repeated"), seeds=seeds) for seeds in (0, 1)),
              raises=ValueError)),
    "tensor_engine.verification:verified": Plant(lambda: verified(_sgd_mlp()[0]), lambda: verified(_credited()[0]),
                                                 fired=lambda v: v.level is not Level.PROVED),
    "tensor_engine.verification:statuses": Plant(lambda: statuses(*_sgd_mlp(), ()), lambda: statuses(*_credited(), ()),
                                                 fired=_unproved),
    "tensor_engine.verification:follows": Plant(lambda: _follows(True), lambda: _follows(False)),
}
