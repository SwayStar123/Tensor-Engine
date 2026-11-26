"""Plants of `tensor_engine.validate` and `tensor_engine.verification`: a check list's judges on single powered checks,
the producers on a corrupted measurement or a mutated rule, the assumption checks on the models their own tests
refute."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from fractions import Fraction
from functools import cache
from unittest import mock

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, derive, derive_for, parameterize, validate, verification
from tensor_engine.assumptions import DENSE_GRADIENT_SUPPORT, DataLaw, GradientScale
from tensor_engine.bounds import Bound
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.fused_reference import sdpa
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.graph import Graph
from tensor_engine.liveness import Liveness
from tensor_engine.validate import (ERROR_RATE, LOWER, UPPER, Check, CheckReading, ConformanceCase, Deviation,
                                    ShippedModel, _checks, _contradicted, _zero_inputs, bounded_radial_share, compare,
                                    conformance, dense_gradient_support, expect, expected_quantities, gate, law_free,
                                    measured, misses, module_conformance, norm_eps_dominance, off, spread_attention,
                                    stale, uniform_ids, use_sum_noncancellation)
from tensor_engine.verification import Level, Verification, _follows_one, failed, follows, statuses, verified
from tests import test_gradient_checks as gradient, test_norm_eps_dominance as eps, test_uniform_ids as ids
from tests.derivation_grid import BASE
from tests.plants import Plant
from tests.test_conformance import MLP, MLP_KWARGS, MLP_SIZES, _shifted_rule
from tests.test_module_conformance import (EXAMPLE, MODULE_SEEDS, MODULE_SIZES, SDPA_EXAMPLE, BiaslessMLP,
                                           DroppedAttention, ReluStack, SharedHeadsAttention, _wrong_reference_on_check)
from tests.test_bounds_rank import _fed, _measured
from tests.test_spread_attention_check import Replayed
from tests.test_use_sum_noncancellation import _module

AT = Check("forward", "h", 0.0, 0.01, 0.01, 8)      # within the allowance, powered
OFF = replace(AT, measured=1.0)                     # a slope off by 1
NOISY = replace(AT, measured=0.0, se=1.0)           # its spread hides a deviation the allowance admits
BELOW = Deviation("forward", "h", UPPER, "a known deviation below the exponent")


def _stale(measured: float) -> list:
    return stale([expect([replace(AT, measured=measured)], [BELOW], "width")], [BELOW], MODULE_SIZES)


def _mlp_fired(checks) -> bool:
    return bool(validate.fired(checks, MLP_SIZES))


def _clean(allowance: float, graph):
    """A clean reading of checks: every expected quantity of ``graph()`` measured (first-step rows included), and `gate`
    neither failing nor underpowered at ``allowance``."""
    return lambda checks: (bool(checks) and measured(checks) == expected_quantities(graph(), first_step=True)
                           and gate(checks, allowance) == ([], []))


MLP_CLEAN = _clean(MLP_SIZES, M.mlp)


def _gated(checks) -> bool:
    return gate(checks, MODULE_SIZES) != ([], [])


def _measure(kwargs: dict) -> tuple:
    """`validate.measure` of `test_conformance`'s MLP width run at ``kwargs``: (d, rules, data, executed)."""
    kwargs = dict(kwargs)
    return validate.measure(M.mlp(), ADAM, "width", kwargs.pop("ratios"), kwargs.pop("base"), {}, step=1, **kwargs)


@cache
def _mlp_measured() -> tuple:
    return _measure(MLP_KWARGS)


@cache
def _mlp_mutated() -> tuple:
    """`_mlp_measured` with `_shifted`'s rule (called under it)."""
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
DROPPED = _h0(lambda i, r, v: None)                                   # never measured
# what a broken executor hands `_checks`, and what it raises
BROKEN = ((_h0(lambda i, r, v: None if i == 0 else v), ValueError),                  # not measured at one ratio
          (_h0(lambda i, r, v: v[:1] if i == 0 else v), ValueError),                 # fewer seeds at one ratio
          (_h0(lambda i, r, v: (float("nan"),) * len(v)), UnsupportedMeasurementError),
          (_h0(lambda i, r, v: (0.0,) * len(v)), ValueError),                        # an unpredicted zero RMS
          (_h0(lambda i, r, v: (0.0, *v[1:])), UnsupportedMeasurementError),         # one seed's zero: no log-slope
          (lambda data: {r: {**found, ("grad", "ghost"): found[H0]} for r, found in data.items()}, ValueError),
          (lambda data: {r: {k: v for k, v in found.items() if k != ("damped", "W_in")}      # W_in's eps unmeasured
                         for r, found in data.items()}, ValueError))
LONE = _h0(lambda i, r, v: (v[0], *(0.0,) * (len(v) - 1)) if i == 0 else v)     # one nonzero seed: no jackknife


def _compared(edit=lambda data: data, measured=_mlp_measured, rules: bool = True) -> list[Check]:
    d, rendered, data, executed = measured()
    data = edit(data)
    return compare(d.graph, d, "width", tuple(data), data, rendered if rules else None, executed=executed)


def _fitted(edit=lambda data: data, measured=_mlp_measured, varying=frozenset(), **executed_fields) -> list[Check]:
    """`_checks` of ``measured``'s data through ``edit``, the rows ``varying`` read as pooling a varying copy count, its
    `Executed` with ``executed_fields`` replaced."""
    d, rules, data, executed = measured()
    data = edit(data)
    return _checks(d.graph, d, rules, "width", tuple(data), data, GradientScale.TRAINING,
                   replace(executed, varying=executed.varying | varying, **executed_fields), step=1)


@contextmanager
def _shifted(mutated: bool, edit=lambda data: data):
    """`validate.measure` replaced by `test_conformance`'s MLP width run (`MLP_KWARGS`, cached), its data through
    ``edit``; with ``mutated``, act's forward rule raised by width^1/2 throughout."""
    with pytest.MonkeyPatch.context() as patch:
        if mutated:
            _shifted_rule(patch, PRIMITIVES["act"], "forward", Mono.of(width=Fraction(1, 2)))
        d, rules, data, executed = _mlp_mutated() if mutated else _mlp_measured()
        patch.setattr(validate, "measure", lambda *args, **kwargs: (d, rules, edit(data), executed))
        yield


def _mlp_conformance(mutated: bool) -> list[Check]:
    with _shifted(mutated):
        return conformance(M.mlp(), ADAM, "width", **MLP_KWARGS)


def _case_measure(mutated: bool = False, edit=lambda data: data, graph=M.mlp) -> list[Check]:
    with _shifted(mutated, edit):
        return ConformanceCase(graph, MLP_SIZES, kwargs=tuple(MLP_KWARGS.items())).measure("width", ADAM)


def _bare_loss() -> Graph:
    """A loss on an input: nothing to measure."""
    g = Graph()
    g.loss(g.input("x", g.dim("in", width=1)))
    return g


@cache
def _derived(build, example, layout: str, axes: tuple | None) -> tuple:
    """(trace, derivation, Adam rules) of ``build`` over ``axes`` (items; None: width 16, 32)."""
    traced = trace(build, example, None if axes is not None else (16, 32), {"x": layout},
                   axes=None if axes is None else dict(axes))
    d = derive(traced.graph)
    return traced, d, parameterize(d, ADAM)


def _biasless() -> tuple:
    return _derived(BiaslessMLP, EXAMPLE, "BF", None)


def _module_clean(result) -> bool:
    """Every axis of `_biasless`'s trace measuring every expected quantity (and its input's forward), with `gate`
    neither failing nor underpowered; nothing unobservable."""
    traced, d, _ = _biasless()
    return set(result) == set(traced.build_axes) and not result.unobservable and all(
        expected_quantities(d.graph) <= measured(checks) and gate(checks, MODULE_SIZES) == ([], [])
        for checks in result.values())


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
    traced, d, rules = _derived(build, example, layout, None if axes is None else tuple(axes.items()))
    return module_conformance(build, example, traced, d, rules, ADAM, **{"seeds": 1, **options})


def _hidden(hidden: bool):
    """`_biasless`'s one-seed run allowing unobservable quantities; with ``hidden``, a trace hiding every quantity, its
    parameters' gradients included, and an executor whose reading is injected empty: an axis with no check. No real
    module was found that hides its parameter and output rows, so the injected reading is the fault."""
    traced, d, rules = _biasless()
    real = validate._module_measure

    def measure(*args, **kwargs):
        data, executed, unchecked, _ = real(*args, **kwargs)
        return {r: {} for r in data}, executed, unchecked, {}
    with pytest.MonkeyPatch.context() as patch:
        if hidden:
            names = (*d.graph.tensors, *d.graph.params)
            traced = replace(traced, unobservable={(quantity, name): "hidden by the plant" for name in names
                                                   for quantity in ("forward", "grad", "delta", "param")})
            patch.setattr(validate, "_module_measure", measure)
        return module_conformance(BiaslessMLP, EXAMPLE, traced, d, rules, ADAM, seeds=1, allow_unobservable=True)


def _dropped():
    """`module_conformance` of SDPA with dropout (no reference path: its internals unobservable), not allowed."""
    traced = trace(DroppedAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"}, check=False)
    d = derive(traced.graph)
    return module_conformance(DroppedAttention, SDPA_EXAMPLE, traced, d, parameterize(d, ADAM), ADAM, seeds=1)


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
           (ValueError, lambda: module_conformance(BiaslessMLP, EXAMPLE, *_biasless(), ADAM, seeds=1, axes=["bogus"])),
           (UnsupportedMeasurementError, _dropped))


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


def _contradicting() -> object:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validate, "_live", gradient.claims_one_dead)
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


DOWN = replace(AT, measured=-1.0, stated=(DENSE_GRADIENT_SUPPORT,))     # a slope 1 below, powered: BELOW's deviation
SEEN = replace(DOWN, expected=BELOW)
UP = replace(SEEN, measured=1.0, expected=replace(BELOW, side=LOWER))
RESTING = replace(BELOW, axis="width", rests_on=DENSE_GRADIENT_SUPPORT)
DERIVED = replace(BELOW, offset=-0.5, derived=True, premises=(DENSE_GRADIENT_SUPPORT,))     # an offset DOWN states


def _expected(deviation: Deviation, check: Check = DOWN) -> list[Check]:
    return expect([check], [deviation], "width")


def _seen(check: Check) -> bool:
    return check.seen(MODULE_SIZES, ERROR_RATE)


def _confirmed(margins: dict, unmeasured: dict | None = None, partial: dict | None = None) -> bool:
    return CheckReading(margins, unmeasured or {}, partial or {}).confirmed


# a copy's second coordinate proved dead
LIVE = Liveness(tensors={}, params={"W": torch.tensor([True, False])}, dims={"W": ("hidden",)}, reasons={},
                invariant={"W": torch.zeros(2, dtype=torch.bool)}, local={})


def _witnessed(reads: list[int], zeros: list[int]) -> bool:
    """`_contradicted` of `LIVE` with the copy's coordinates read at ``reads`` seeds, zero at ``zeros`` of them."""
    return _contradicted(LIVE, {"W": (torch.tensor(reads), torch.tensor(zeros))}, 1, 0, False)


def _counted(dead: int, missing: int, lookup: bool) -> bool:
    """`_contradicted` by count: a module's labels, none a liveness key."""
    return _contradicted(LIVE, {"up.weight": (torch.tensor([3]), torch.tensor([0]))}, dead, missing, lookup)


def _zeros(runs) -> str | None:
    """`_zero_inputs` of the mlp's first op, reading its first input in ``runs`` (a list of executions, or why none)."""
    op = M.mlp().ops[0]
    return _zero_inputs({op: runs}, {op: [0]})


NOTED = Verification(Level.STATED, stated=("an assumption",))
MISSED = replace(NOTED, level=Level.CONFORMANCE_FAILED, misses=("param W: off",))


@cache
def _use_count_args(zero_writes: bool):
    """The arguments of `_verify_use_counts` at the first step of a looped block whose tied W reads the stream
    (`tests.test_bounds_rank._fed`), its writes zero at init (every layer then reads the stream's start) or not."""
    with mock.patch.object(validate, "_verify_use_counts", wraps=validate._verify_use_counts) as spy:
        # the zero writes' shortfall is refused after the count returned it
        with pytest.raises(UnsupportedMeasurementError) if zero_writes else nullcontext():
            _measured(_fed(lambda g, c: c, zero_writes=zero_writes), 4, 8)
    return spy.call_args.args, spy.call_args.kwargs


def _use_counts(zero_writes: bool = False):
    args, kwargs = _use_count_args(zero_writes)
    return validate._verify_use_counts(*args, **kwargs)


USE = torch.ones(3, 4)


def _count(graph=None, expected=None, values=lambda t: [USE]):
    """`_verify_use_counts` on x (4 features) read by W (`_single`): ``values`` records every tensor, 3 rows of x."""
    graph = graph or _single()
    return validate._verify_use_counts(graph, expected or {"W": 3}, values, lambda dim: dim.base_size, first=True)


def _single(bias: bool = False) -> Graph:
    g = Graph()
    h = g.linear(g.input("x", g.dim("in", base_size=4)), g.dim("hidden", width=1, base_size=4), "W")
    g.loss(g.bias(h, "b") if bias else h)
    return g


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
        Plant(lambda: _expected(replace(RESTING, axis="depth")), lambda: _expected(RESTING), fired=_gated),
        Plant(lambda: _expected(RESTING, replace(DOWN, stated=())), lambda: _expected(RESTING), fired=_gated),
        Plant(lambda: expect([AT], [replace(BELOW, name="misspelt")], "width"),
              lambda: expect([AT], [BELOW], "width"), raises=ValueError),
        Plant(lambda: expect([replace(AT, bound=Bound(UPPER, "a derived bound"))], [BELOW], "width"),
              lambda: expect([AT], [BELOW], "width"), raises=ValueError),
        Plant(lambda: _expected(DERIVED, AT), lambda: _expected(DERIVED), raises=ValueError)),
    "tensor_engine.validate:stale": Plant(lambda: _stale(0.0), lambda: _stale(-1.0), fired=bool),
    "tensor_engine.validate:Check.seen": (
        Plant(lambda: _seen(SEEN), lambda: _seen(replace(SEEN, se=1.0))),            # underpowered
        Plant(lambda: _seen(SEEN), lambda: _seen(replace(SEEN, measured=-0.1))),     # within the allowance
        Plant(lambda: _seen(SEEN), lambda: _seen(DOWN)),                             # no deviation
        Plant(lambda: _seen(UP), lambda: _seen(replace(SEEN, measured=1.0)))),       # beyond on the closed side
    "tensor_engine.validate:CheckReading.confirmed": (
        Plant(lambda: _confirmed({}), lambda: _confirmed({"a": (2.0,)})),
        Plant(lambda: _confirmed({"a": (0.5,)}), lambda: _confirmed({"a": (2.0,)})),
        Plant(lambda: _confirmed({"a": (2.0,)}, {"b": "unread"}), lambda: _confirmed({"a": (2.0,)})),
        Plant(lambda: _confirmed({"a": (2.0,)}, partial={"a": "rows unread"}), lambda: _confirmed({"a": (2.0,)}))),
    "tensor_engine.validate:_contradicted": (
        Plant(lambda: _witnessed([3, 3], [0, 0]), lambda: _witnessed([3, 0], [0, 0])),     # only the live one read
        Plant(lambda: _witnessed([3, 3], [0, 0]), lambda: _witnessed([3, 3], [0, 3])),     # zero at every seed
        Plant(lambda: _counted(2, 1, False), lambda: _counted(2, 1, True)),
        Plant(lambda: _counted(2, 1, False), lambda: _counted(1, 1, False))),
    "tensor_engine.validate:_zero_inputs": (
        Plant(lambda: _zeros("not executed"), lambda: _zeros([((torch.ones(2),), None, None)])),
        Plant(lambda: _zeros([((torch.ones(2),), None, None), ((torch.tensor([1.0, 0.0]),), None, None)]),
              lambda: _zeros([((torch.ones(2),), None, None)]))),
    "tensor_engine.validate:ConformanceCase.measure": (
        Plant(lambda: _case_measure(True), _case_measure, fired=_mlp_fired, silent=MLP_CLEAN),
        Plant(lambda: _case_measure(edit=DROPPED), _case_measure, raises=ValueError),
        Plant(lambda: _case_measure(graph=_bare_loss), _case_measure, raises=ValueError)),
    "tensor_engine.validate:conformance": Plant(lambda: _mlp_conformance(True), lambda: _mlp_conformance(False),
                                                fired=_mlp_fired, silent=MLP_CLEAN),
    "tensor_engine.validate:compare": (
        Plant(lambda: _compared(STEEPER), _compared, fired=_mlp_fired, silent=MLP_CLEAN),
        Plant(lambda: _compared(measured=_cheap, rules=False), lambda: _compared(measured=_cheap), raises=ValueError)),
    "tensor_engine.validate:_checks": (
        Plant(lambda: _fitted(STEEPER), _fitted, fired=_mlp_fired, silent=MLP_CLEAN),
        *(Plant(lambda edit=edit: _fitted(edit, _cheap), lambda: _fitted(measured=_cheap), raises=error)
          for edit, error in BROKEN),
        Plant(lambda: _fitted(LONE, _cheap, frozenset({H0})), lambda: _fitted(measured=_cheap),
              raises=UnsupportedMeasurementError),
        Plant(lambda: _fitted(measured=_cheap, optimizer=None), lambda: _fitted(measured=_cheap), raises=ValueError)),
    "tensor_engine.validate:module_conformance": (
        Plant(lambda: _module_run(True), lambda: _module_run(False),
              fired=lambda result: any(validate.fired(checks, MODULE_SIZES) for checks in result.values()),
              silent=_module_clean),
        Plant(lambda: _hidden(True), lambda: _hidden(False), raises=ValueError),
        *(Plant(misuse, _misused, raises=error) for error, misuse in MISUSES)),
    "tensor_engine.validate:_ModuleRecorder.check_reference": Plant(lambda: _sdpa_run(True), lambda: _sdpa_run(False),
                                                                    raises=AssertionError),
    "tensor_engine.validate:law_free": Plant(
        lambda: law_free(_transformer().derivation.graph, _op(_transformer(), "probs0")),
        lambda: law_free(_transformer().derivation.graph, _op(_transformer(), "embed"))),
    "tensor_engine.validate:ShippedModel.undeclared": Plant(
        lambda: _transformer().undeclared(_op(_transformer(), "probs0")),
        lambda: _transformer().undeclared(_op(_transformer(), "embed"))),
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
        Plant(_contradicting, lambda: dense_gradient_support(gradient._shipped(gradient._dense_mlp(), gradient.MLP,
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
    "tensor_engine.validate:_verify_use_counts": (
        Plant(lambda: _use_counts(True), _use_counts, fired=bool),
        Plant(lambda: _count(expected={"W": 4}), _count, raises=ValueError),
        Plant(lambda: _count(_single(bias=True), {"W": 3, "b": 1}), lambda: _count(_single(bias=True)),
              raises=UnsupportedMeasurementError),
        Plant(lambda: _count(values=lambda t: {}[t.name]), _count, raises=UnsupportedMeasurementError),
        Plant(lambda: _count(values=lambda t: [USE.long()]), _count, raises=UnsupportedMeasurementError),
        Plant(lambda: _count(values=lambda t: [USE, USE[:2]]), _count, raises=UnsupportedMeasurementError)),
    "tensor_engine.validate:_repeats": (
        Plant(lambda: validate._repeats(USE, [USE[:2], USE.clone()]),
              lambda: validate._repeats(USE, [USE[:2], 2 * USE])),
        Plant(lambda: validate._repeats((USE,), [(USE.clone(),)]), lambda: validate._repeats((USE,), []))),
    "tensor_engine.validate:_repeats.<locals>.same": tuple(
        Plant(lambda: validate._repeats((USE, USE), [(USE.clone(), USE.clone())]),
              lambda other=other: validate._repeats((USE, USE), [other]))
        for other in ((USE,), (USE, 2 * USE), (USE, USE.reshape(1, 3, 4)))),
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
    "tensor_engine.verification:_follows_one": (
        Plant(lambda: _follows_one(replace(NOTED, level=Level.PROVED), NOTED), lambda: _follows_one(NOTED, NOTED)),
        Plant(lambda: _follows_one(replace(NOTED, misses=MISSED.misses), NOTED), lambda: _follows_one(MISSED, NOTED)),
        Plant(lambda: _follows_one(replace(NOTED, stated=()), NOTED), lambda: _follows_one(NOTED, NOTED)),
        Plant(lambda: _follows_one(replace(MISSED, misses=("param V: off", *MISSED.misses)), MISSED),
              lambda: _follows_one(replace(MISSED, misses=(*MISSED.misses, "param V: off")), MISSED))),
}

NOT_CHECKS = {
    "tensor_engine.validate:CheckReading.__deepcopy__": "a read-only reading's copy is itself",
    "tensor_engine.validate:Deviation.bounded": "whether an offset or a cap is set, a label of the deviation",
    "tensor_engine.validate:counted_uses.<locals>.reads_uses": "whether a rank reading has a uses term, a lookup",
    "tensor_engine.verification:credited": "a claim's credit lookup (`claims.credit.BRIDGES`)",
}
