"""Planted faults of engine refusals: the probes', rule data's, update norms', TP tape's, rule language's, concat's,
exact LP's and the small modules' input checks."""
from __future__ import annotations

import contextlib
import functools
import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from tensor_engine import (ADAM, claims, derive, derive_for, export_rules, lp, max_norm, parameterize, probes,
                           rules_data)
from tensor_engine import rulelang as lang
from tensor_engine import uniqueness as uq
from tensor_engine.assumptions import (ATTAINED_STEP_MAGNITUDE, MOVING_BETA_STEP_BOUND, NORMALISATION_FLOOR,
                                       Assumptions, Stated)
from tensor_engine.calculus import (MOMENTUM, Elementwise, Identity, Orthogonal, SecondMoment, deduplicated,
                                    executed_transforms)
from tensor_engine.dual import Dual
from tensor_engine.errors import (CertificateValidationError, DerivationError, FirstStepRefused, LimitRefusal,
                                  ScaleTooComplex, UnsupportedMeasurementError)
from tensor_engine.exponents import ONE, Mono, leading, mono_max, mono_min
from tensor_engine.filter_transforms import AdEMAMix
from tensor_engine.graph import Graph
from tensor_engine.lp import FeasibleRows
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.newton_schulz import _quintic_record
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.param_geometry import ParamGeometry, param_geometry
from tensor_engine.parameterization import MultiplierFree
from tensor_engine.physical_layout import PhysicalLayout
from tensor_engine.primitives import expand
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.concat import Concat
from tensor_engine.primitives.softmax import ScoreRows
from tensor_engine import roles
from tensor_engine.rulelang import RuleSet, semantics
from tensor_engine.rulelang.semantics import _op_env
from tensor_engine.rules_data import DecayRadius
from tensor_engine.sde import BaseHyperparameters, base_of
from tensor_engine.step_constants import Stat
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import spaces, subleading
from tensor_engine.tp.series import Floor, Origin, Scalar, Series, Term
from tensor_engine.tp.subleading import SubleadingUndefined
from tensor_engine.tp.tape import Layout, Node, Tape
from tensor_engine.unit_ball import UnitBall
from tensor_engine.update_norms import Balanced, Clipped, PostSecondMoment, SignOrthogonal, UnitRMS
from tests.plants import Plant, calls, guards, raiser
from tests.plants.refusals_0 import CAUSAL
from tests.plants.render import premised_json
from tests.step_constants_cases import ATTENTION_BASE, _attention_graph, _expand_graph, _law, predict
from tests.test_capture import RANK_ONE, _block as _capture_block
from tests.test_dual_max_norm import ATOMS, THIRDS, _packed
from tests.test_rules_data import _hand_graph
from tests.tp_primitive_cases import _extents, _physical_layout_cases, _stored
from tests.test_uniqueness import A, B, _lp as _uniqueness_lp

NAN = float("nan")
NOT_CHECKS = {
    "tensor_engine.update_norms:SignOrthogonal.limit_rule": "unplantable clean case: an unconditional refusal (no "
                                                            "limit of Newton-Schulz of Sign(M)), every call raises",
    "tensor_engine.tp.tape:Node.__init__.<locals>.unset": "unplantable clean case: the noise sentinel of a node whose "
                                                          "producer set none, every call raises",
    "tensor_engine.rulelang.semantics:_eval_Fail": "unplantable clean case: a `Fail` node's evaluation is its "
                                                   "refusal, every call raises",
    **{f"tensor_engine.rulelang.semantics:_Recorder.{name}": f"unplantable clean case: a regime declaration's "
                                                             f"recorder has no {name}, every read raises"
       for name in ("assumptions", "channel")},
}


def _ones(*shape):
    return torch.ones(*shape, dtype=torch.float64)


# ---- probes --------------------------------------------------------------------------------------------------------
@functools.cache
def _stepped(optimizer=torch.optim.Adam):
    """A one-parameter model after one step of ``optimizer`` (None: never stepped, an Adam)."""
    weight = nn.Parameter(_ones(2))
    opt = (optimizer or torch.optim.Adam)([weight])
    if optimizer is not None:
        weight.grad = _ones(2)
        opt.step()
    return weight, opt


def _adam(group=None, optimizer=torch.optim.Adam):
    weight, opt = _stepped(optimizer)
    return probes._adam_metric(weight, opt.param_groups[0] if group is None else group, opt)


class _Stacked:
    """An optimizer whose state is per member (`EngineOptimizer`'s stacked state)."""

    def __init__(self, weight):
        self.state = {weight: {"members": ()}}


EPS = {"eps": 1e-8}      # a stock optimizer's group: its metric is inferred


def _metric(group, optimizer=torch.optim.Adam):
    weight, opt = _stepped(optimizer)
    return probes._metric_diagonal(weight, group, opt)


def _use(rows=2, fan_in=3, fan_out=4, fill=_ones):
    return fill(rows, fan_in), fill(rows, fan_out)


def _response(states, transform=Identity(), histories=None):
    return probes.optimizer_response_fraction(states, transform, histories=histories, betas=(0.0, 0.0))


class _Silent:
    """A transform whose execution returns no update."""

    def execute(self, *args, **kwargs):
        return None


RESPONSE = ((*_use(), _ones(4, 3)),)


def _noise(gradients=2, groups=None, small_batch=1):
    model = nn.Linear(2, 1, bias=False).double()
    weight = model.weight
    draws = [{weight: torch.full_like(weight, float(i + 1))} for i in range(gradients)]
    return probes.gradient_noise_scale(model, draws, groups and [{"params": [weight], "name": n} for n in groups],
                                       small_batch_size=small_batch)


PROBES = {
    "tensor_engine.probes:_finite": guards(probes._finite, (_ones(2), "x"),
                                           {(torch.tensor([NAN]), "x"): UnsupportedMeasurementError}),
    "tensor_engine.probes:_adam_metric": (
        Plant(lambda: probes._adam_metric(*_stepped()[:1], {}, None), _adam, raises=ValueError),
        Plant(lambda: probes._adam_metric(_stepped()[0], {}, _Stacked(_stepped()[0])), _adam,
              raises=UnsupportedMeasurementError),
        Plant(lambda: _adam(optimizer=None), _adam, raises=ValueError),
        Plant(lambda: _adam({"betas": (0.9, 0.999)}), _adam, raises=ValueError)),
    "tensor_engine.probes:_metric_diagonal": (
        *guards(_metric, (EPS,), (({"metric": "muon"},), ({"metric": "fisher"},), (EPS, torch.optim.RMSprop)),
                (UnsupportedMeasurementError, ValueError, UnsupportedMeasurementError)),
        *guards(_metric, ({"transform": Identity()},), (({"transform": Orthogonal()},),),
                UnsupportedMeasurementError)),
    "tensor_engine.probes:_participation_ratio": guards(probes._participation_ratio, (_ones(3),),
                                                        {(torch.zeros(3),): UnsupportedMeasurementError}),
    "tensor_engine.probes:_decay": guards(probes._decay, (torch.tensor([3.0, 2.0, 1.0]),),
                                          {(torch.tensor([1.0, 0.0]),): UnsupportedMeasurementError}),
    "tensor_engine.probes:muon_effective_rank": guards(probes.muon_effective_rank, (torch.eye(2),), ((_ones(3),),)),
    "tensor_engine.probes:attention_effective_keys": (
        Plant(lambda: probes.attention_effective_keys(_ones(2, 2, 3), head_dim=-1),
              lambda: probes.attention_effective_keys(_ones(2, 2, 3) / 3), raises=ValueError),
        Plant(lambda: probes.attention_effective_keys(torch.zeros(2, 2, 3)),
              lambda: probes.attention_effective_keys(_ones(2, 2, 3) / 3), raises=UnsupportedMeasurementError)),
    "tensor_engine.probes:effective_positions": guards(probes.effective_positions, ([_ones(3), _ones(3)],), (([],),)),
    "tensor_engine.probes:position_correlation_beta": guards(
        probes.position_correlation_beta, ([_ones(2), torch.tensor([1.0, -1.0])],),
        {((_ones(2),),): ValueError, ((torch.zeros(2), torch.zeros(2)),): UnsupportedMeasurementError}),
    "tensor_engine.probes:tested_use_noncancellation": guards(
        probes.tested_use_noncancellation, (_ones(2, 3), _ones(3), 2.0),
        {(_ones(3), _ones(3), 2.0): ValueError, (_ones(2, 3), _ones(3), NAN): UnsupportedMeasurementError,
         (_ones(2, 3), _ones(3), 0.5): ValueError, (torch.zeros(2, 3), _ones(3), 2.0): UnsupportedMeasurementError}),
    "tensor_engine.probes:optimizer_response_fraction": (
        *guards(_response, (RESPONSE,), {
            ((),): ValueError, (RESPONSE, Identity(), ((), ())): ValueError,
            (((_ones(2, 3), _ones(3, 4), _ones(4, 3)),),): ValueError,
            (((_ones(0, 3), _ones(0, 4), _ones(4, 3)),),): ValueError,
            (((*_use(), _ones(4, 5)),),): ValueError, (RESPONSE, Identity(), ((_ones(5, 5),),)): ValueError,
            (((*_use(), _ones(2, 3)),),): ValueError, (((*_use(), torch.zeros(4, 3)),),): UnsupportedMeasurementError}),
        Plant(lambda: _response(RESPONSE, _Silent()), lambda: _response(RESPONSE), raises=AssertionError)),
    "tensor_engine.probes:gradient_noise_scale": guards(_noise, (), {
        (1,): ValueError, (2, None, 0): ValueError, (2, ("overall",)): ValueError}),
}


# ---- rule data -----------------------------------------------------------------------------------------------------
def _item(name="planted", irreducible=None) -> dict:
    """A serialised stated premise (`rules_data._stated`)."""
    return {"name": name, "statement": "s", "check": "", "special_cases": [], "references": [],
            "at": [], "kinds": [], "reasons": [], "family": None, "convention": False, "irreducible": irreducible}


def _declared_law(tokens=(0.5, 0.5)):
    return _item("data law", {"owner": "DataLaw", "values": {"tokens": tokens, "targets": tokens}})


@functools.cache
def _capture_json() -> str:
    """W_q's capture certificate in a rank-one Muon block's export (`tests.test_capture.rank_one_export`)."""
    d = derive_for(_capture_block("silu", True, rope=False), RANK_ONE)
    data = export_rules(d, parameterize(d, RANK_ONE), optimizer=RANK_ONE, base_sizes={"width": 32})
    return json.dumps(data["parameters"]["W_q"]["capture"])


def _capture(damage=lambda c: None):
    data = json.loads(_capture_json())
    damage(data)
    return rules_data._load_capture(data, "W_q", ())


def _deep_capture():
    """The certificate with a depth obligation (its own): every obligation read whole."""
    return _capture(lambda c: c.update(depth=c["own"]))


def _chained_floor():
    """Attainment -> the floor -> a planted child, one claim declaring both pairs: a chain at one use."""
    claim = claims.CLAIMS["attained_damping_floor"]
    child = Stated("planted child", "c")
    floor = replace(NORMALISATION_FLOOR, entails=((child, claim.name),))
    attained = replace(ATTAINED_STEP_MAGNITUDE, entails=((floor, claim.name),))
    pairs = ((attained.name, floor.name), (floor.name, child.name))
    with mock.patch.dict(claims.CLAIMS, {claim.name: replace(claim, entails=pairs)}):
        return deduplicated((attained, floor, child))


def _referencing(claim: str) -> Stated:
    """A parent proved by ``claim`` (`adam_clock_bound` discharges `MOVING_BETA_STEP_BOUND` alone)."""
    return replace(ATTAINED_STEP_MAGNITUDE, references=(claim,))


def _floor_record(claim="attained_damping_floor", parent=ATTAINED_STEP_MAGNITUDE):
    """The damping floor deduplicated beside attainment (`rules_data._load_deduplicated`), its claim ``claim``."""
    return [{"child": rules_data._stated(NORMALISATION_FLOOR), "parent": rules_data._stated(parent), "claim": claim}]


def _own(**change):
    return lambda c: c["own"].update(change)


CAPTURE_FAULTS = {
    "_load_capture": (lambda c: c.update(position_null=0), lambda c: c.update(first_update=True),
                      lambda c: c.update(first_update=0), lambda c: c.update(law_rests_on=None),
                      lambda c: c.pop("law")),
    "_load_capture.<locals>.obligation": (lambda c: c.update(own=3), _own(reason=3), _own(rests_on=None),
                                          lambda c: c["own"].update(correction=c["population"]["correction"])),
}


@functools.cache
def _hand():
    """A two-layer derivation and its Adam rules, whose provenance ablations re-derive (`tests.test_rules_data`)."""
    d = derive(_hand_graph())
    return d, parameterize(d, ADAM)


def _provenance(extra=()):
    d, rules = _hand()
    return rules_data._provenance(d, rules | {name: rules["in"] for name in extra}, ADAM, MultiplierFree(), None,
                                  DecayRadius.UPDATE, None)


def _invalid_certificate(*args, **kwargs):
    raise CertificateValidationError("planted: an ablation's solver certificate is invalid")


def _verifications(change=None):
    verification = dict(_hand()[1]["out"].verification)
    if change:
        verification["lr"] = replace(verification["lr"], misses=("planted miss",))
    return rules_data._links(verification)


MONO = {"kind": "mono", "exponents": {"width": "1/2"}}
RULES_DATA = {
    "tensor_engine.rules_data:_rational": guards(rules_data._rational, ("1/2", "f"), (("one half", "f"),)),
    "tensor_engine.rules_data:_load_infinite": guards(rules_data._load_infinite, (2.0, "f"), ((True, "f"),)),
    "tensor_engine.rules_data:_decode_mono": guards(rules_data._decode_mono, (MONO, "f"), (({"kind": "mono"}, "f"),)),
    "tensor_engine.rules_data:_decode_monomial_expression": guards(
        rules_data._decode_monomial_expression, (MONO, "f"), (({"kind": "max", "terms": [MONO]}, "f"),)),
    "tensor_engine.rules_data:_decode_expression": guards(
        rules_data._decode_expression, ({"kind": "min", "terms": [MONO]}, "f"), (
        ({"kind": "min", "terms": []}, "f"), ({"kind": "sum", "terms": [MONO]}, "f"))),
    "tensor_engine.rules_data:_validate_base_sizes": guards(
        rules_data._validate_base_sizes, ({"width": 8}, {"width"}), (({}, {"width"}), ({"width": -8}, {"width"}))),
    "tensor_engine.rules_data:_load_decided": guards(
        rules_data._load_decided, ({"name": "n", "outcome": "derived", "reason": "r"}, "d"),
        (({"name": "n", "outcome": "derived"}, "d"),)),
    "tensor_engine.rules_data:_load_stated": guards(rules_data._load_stated, (_declared_law(), "s"), (
        ({**_item(), "check": None}, "s"), (_item(irreducible={"owner": "Nobody"}), "s"),
        (_declared_law(None), "s"), ({k: v for k, v in _item().items() if k != "family"}, "s"))),
    "tensor_engine.rules_data:_load_premises": guards(
        rules_data._load_premises, (json.loads(premised_json())["parameters"]["fc1.weight"], "p"),
        (({"premises": None}, "p"), ({"premises": [_item()]}, "p"))),
    **{f"tensor_engine.rules_data:{key}": tuple(Plant(lambda d=d: _capture(d), _deep_capture, raises=ValueError)
                                               for d in faults) for key, faults in CAPTURE_FAULTS.items()},
    "tensor_engine.rules_data:_load_deduplicated": guards(
        rules_data._load_deduplicated, (_floor_record(), (ATTAINED_STEP_MAGNITUDE,), "p"),
        ((None, (ATTAINED_STEP_MAGNITUDE,), "p"), ([None], (ATTAINED_STEP_MAGNITUDE,), "p"), (_floor_record(), (), "p"),
         (_floor_record(), (ATTAINED_STEP_MAGNITUDE, NORMALISATION_FLOOR), "p"),
         (_floor_record("capture_frame"), (ATTAINED_STEP_MAGNITUDE,), "p"),
         (_floor_record(parent=replace(ATTAINED_STEP_MAGNITUDE, check="planted")),
          (replace(ATTAINED_STEP_MAGNITUDE, check="planted"),), "p"))),
    "tensor_engine.calculus:deduplicated": (
        Plant(_chained_floor, lambda: deduplicated((ATTAINED_STEP_MAGNITUDE, NORMALISATION_FLOOR)), raises=ValueError),),
    "tensor_engine.assumptions:Stated.entailment": guards(
        lambda parent: parent.entailment(NORMALISATION_FLOOR), (ATTAINED_STEP_MAGNITUDE,), (
            (replace(ATTAINED_STEP_MAGNITUDE, entails=((NORMALISATION_FLOOR, "capture_frame"),)),),
            (replace(ATTAINED_STEP_MAGNITUDE, entails=((NORMALISATION_FLOOR, "planted"),)),))) + (
        Plant(lambda: ATTAINED_STEP_MAGNITUDE.entailment(NORMALISATION_FLOOR),
              lambda: NORMALISATION_FLOOR.entailment(ATTAINED_STEP_MAGNITUDE)),),
    "tensor_engine.assumptions:Stated.reports": (
        *guards(lambda claim: _referencing(claim).reports(MOVING_BETA_STEP_BOUND), ("adam_clock_bound",),
                (("planted",),)),
        Plant(lambda: _referencing("adam_clock_bound").reports(NORMALISATION_FLOOR),     # a claim discharging another
              lambda: _referencing("adam_clock_bound").reports(MOVING_BETA_STEP_BOUND)),
        Plant(lambda: replace(ATTAINED_STEP_MAGNITUDE, check="planted").reports(NORMALISATION_FLOOR),
              lambda: ATTAINED_STEP_MAGNITUDE.reports(NORMALISATION_FLOOR))),
    "tensor_engine.sde:base_of": Plant(lambda: base_of({"w": 1.0}, "b", "base_lr"),
                                       lambda: base_of({"w": 1.0}, "w", "base_lr"), raises=ValueError),
    "tensor_engine.sde:BaseHyperparameters.__post_init__": guards(
        BaseHyperparameters, ((0.9, 0.999), 1e-8), (([0.9, 0.999], 1e-8), ((0.9, 0.999), "1e-8"), ((0.9,), 1e-8),
                                                    ((0.9, 1.0), 1e-8), ((0.9, 0.999), -1e-8),
                                                    ((0.9, 0.999), float("inf")), ((0.9, 0.999), float("nan")))),
    "tensor_engine.rules_data:_links": Plant(lambda: _verifications(True), _verifications, raises=ValueError),
    "tensor_engine.rules_data:_provenance": (
        Plant(lambda: _provenance(("ghost",)), _provenance, raises=ValueError),
        Plant(mock.patch.object(rules_data, "derive", _invalid_certificate)(_provenance), _provenance,
              raises=CertificateValidationError)),
}


# ---- update norms --------------------------------------------------------------------------------------------------
TRANSFORMS = {t.name: t for t in executed_transforms()}


def _corrupted(transform, **fields):
    """``transform`` with ``fields`` set past its constructor's checks (an invariant a later change could break)."""
    for name, value in fields.items():
        object.__setattr__(transform, name, value)
    return transform


class _Spread:
    """A transform whose undamped output is the raw quintic iteration: not homogeneous (`newton_schulz`)."""
    name = "planted"
    output = _quintic_record(MOMENTUM)

    def below_damping_degree(self):
        return None


def _geometry(uses):
    return ParamGeometry(WIDTH, WIDTH, base_fan_in=64, base_fan_out=64, base_uses=8, uses=uses)


def _constructed(cls, faults: dict, **clean) -> tuple[Plant, ...]:
    """``faults``: keyword arguments of ``cls`` -> the refusal its constructor raises; ``clean``: the silent ones."""
    return tuple(Plant(lambda k=k: cls(**dict(k)), lambda: cls(**clean), raises=raises)
                 for k, raises in faults.items())


WIDTH = Mono.of(width=1)
UPDATE_NORMS = {
    "tensor_engine.update_norms:UnitRMS.__post_init__": _constructed(UnitRMS, {
        (("by", "norm"),): ValueError, (("gamma", 0.0),): ValueError}),
    "tensor_engine.update_norms:UnitRMS._shape_rms": Plant(
        lambda: UnitRMS(inner=Elementwise())._shape_rms(4, 4), lambda: UnitRMS()._shape_rms(4, 4),
        raises=DerivationError),
    "tensor_engine.update_norms:Clipped.__post_init__": _constructed(Clipped, {
        (("d", 0.0),): ValueError, (("inner", TRANSFORMS["adam_trust"]),): ValueError}),
    "tensor_engine.update_norms:Balanced.__post_init__": _constructed(Balanced, {
        (("rank", WIDTH),): ValueError, (("iterations", 2),): ValueError, (("side", "both"),): ValueError,
        (("tau", -1.0),): ValueError}),
    "tensor_engine.update_norms:PostSecondMoment.__post_init__": (
        *_constructed(PostSecondMoment, {(("block", SecondMoment.FACTORED),): ValueError,
                                         (("inner", Orthogonal(rank=Mono.of(width="1/2"))),): DerivationError}),
        *_constructed(PostSecondMoment, {(("inner", TRANSFORMS["ademamix_adam"]), ("beta", None)): DerivationError},
                      beta=None)),
    "tensor_engine.update_norms:PostSecondMoment._beta": guards(     # memory 1: its two tails' ratios round apart
        lambda betas: PostSecondMoment(inner=AdEMAMix(memory=1.0), beta=None)._beta(betas), ((0.9, 0.999),),
        [((0.3, 0.999),)], DerivationError),
    "tensor_engine.update_norms:PostSecondMoment.below_damping_degree": Plant(
        lambda: _corrupted(PostSecondMoment(inner=Orthogonal(orthogonaliser="exact_polar")),
                           inner=_Spread()).below_damping_degree(),
        lambda: PostSecondMoment(inner=Orthogonal(orthogonaliser="exact_polar")).below_damping_degree(),
        raises=DerivationError),
    "tensor_engine.update_norms:SignOrthogonal.__post_init__": _constructed(SignOrthogonal, {
        (("rank", WIDTH),): ValueError}),
    "tensor_engine.update_norms:SignOrthogonal.resolved": Plant(
        lambda: SignOrthogonal(rank="auto").resolved(_geometry(WIDTH)),
        lambda: SignOrthogonal(rank="auto").resolved(_geometry(ONE)), raises=DerivationError),
    "tensor_engine.update_norms:SignOrthogonal.first_step": Plant(
        lambda: SignOrthogonal().first_step(replace(_law(uses=1), matrix=False), DEFAULT_BETAS),
        lambda: SignOrthogonal().first_step(_law(uses=1), DEFAULT_BETAS), raises=FirstStepRefused),
}


# ---- TP tape -------------------------------------------------------------------------------------------------------
def _graph(**dims) -> Graph:
    """A graph of nothing but ``dims`` (name -> width power)."""
    graph = Graph()
    for name, width in dims.items():
        graph.dim(name, width=width)
    return graph


def _layout() -> Layout:
    """Growing dims a, b, with a source V along both and U along a."""
    graph = _graph(a=1, b=1)
    a, b = graph.dims["a"], graph.dims["b"]
    layout = Layout(graph, {"a": 4, "b": 4}, 2)
    layout.add_source("V", [a, b])
    layout.add_source("U", [a])
    return layout


def _dims(*names):
    graph = _layout().graph
    return [graph.dims[name] for name in names]


def _derived(layout=None):
    """V's CLT fluctuation kept along a (the derived key V@a) in ``layout``."""
    return (layout or _layout()).collapsed({"V": -1}, _dims("a"))


def _with_derived(check, *args, base=None):
    """``check`` of a layout holding the derived key, on (its parity times ``base``, *args)."""
    layout = _layout()
    return getattr(layout, check)({**_derived(layout), **(base or {})}, *args)


def _series(parity):
    return Series({Fraction(0): Term(torch.ones(4), parity)})


def _node(mask=None, shape=(2, 4)):
    return Node(Series.of(torch.ones(2, 4)), ("B", *_dims("a")), shape, "x", mask)


def _on_tape(op, *args, mask=None, **options):
    """``Tape.op`` on a (B, a) node (masked: ``mask``)."""
    return getattr(Tape(_layout()), op)(_node(mask), *args, **options)


def _smooth(shift=Fraction(0), radial=None):
    return Tape(_layout()).smooth(torch.tanh, [_node()], [3], ("B", *_dims("a")), shift=shift, radial=radial, odd=True)


MASK = torch.ones(2, 4, dtype=torch.bool)
TAPE = {
    "tensor_engine.tp.tape:Layout.__init__": tuple(
        Plant(lambda a=a: Layout(_graph(**a[0]), a[1], 8), _layout, raises=raises) for a, raises in (
            (({"a@b": 1}, {"a@b": 4}), LimitRefusal), (({"a": 2}, {"a": 4}), LimitRefusal),
            (({"a": 1}, {"a": 0.01}), ValueError), (({"a": 0}, {"a": 2.5}), ValueError))),
    "tensor_engine.tp.tape:Layout.add_source": Plant(lambda: _layout().add_source("V@a", _dims("a")),
                                                     lambda: _layout().add_source("W", _dims("a")), raises=ValueError),
    "tensor_engine.tp.tape:Layout.collapsed": Plant(lambda: _layout().collapsed({"Z": -1}, _dims("a")), _derived,
                                                    raises=ValueError),
    "tensor_engine.tp.tape:Layout.keeps_derived_axes": Plant(
        lambda: _with_derived("keeps_derived_axes", _dims("b"), "map"),
        lambda: _with_derived("keeps_derived_axes", _dims("a"), "map"), raises=LimitRefusal),
    "tensor_engine.tp.tape:Layout.keeps_unmapped_axes": tuple(
        Plant(lambda k=k: _layout().keeps_unmapped_axes(_series({k: -1}), frozenset("a"), "map"),
              lambda: _layout().keeps_unmapped_axes(_series({"U": -1}), frozenset("b"), "map"), raises=raises)
        for k, raises in (("Z", ValueError), ("U", LimitRefusal))),
    "tensor_engine.tp.tape:Layout.sum_of": Plant(lambda: _layout().sum_of({"Z": -1}, _dims("a", "b"), []),
                                                 lambda: _layout().sum_of({"Z": -1}, _dims("a"), []),
                                                 raises=LimitRefusal),
    "tensor_engine.tp.tape:Layout._reject_shared_draws": Plant(
        lambda: _with_derived("_reject_shared_draws", ["a"], base={"V": -1}),
        lambda: _layout()._reject_shared_draws({"V": -1}, ["a"]), raises=LimitRefusal),
    "tensor_engine.tp.tape:Node.__init__": Plant(lambda: _node(shape=(4,)), _node, raises=ValueError),
    "tensor_engine.tp.tape:Tape.scale": Plant(lambda: _on_tape("scale", Scalar(0.0), mask=MASK),
                                              lambda: _on_tape("scale", Scalar(2.0), mask=MASK), raises=LimitRefusal),
    "tensor_engine.tp.tape:Tape.reduce": Plant(lambda: _on_tape("reduce", (1,), ("B", *_dims("a"))),
                                               lambda: _on_tape("reduce", (1,), ("B",)), raises=ValueError),
    "tensor_engine.tp.tape:Tape.linear_map": Plant(lambda: _on_tape("linear_map", lambda c: c.sum(-1), ("B",)),
                                                   lambda: _on_tape("linear_map", lambda c: 2 * c, ("B", *_dims("a"))),
                                                   raises=LimitRefusal),
    "tensor_engine.tp.tape:Tape.smooth": Plant(lambda: _smooth(Fraction(-1, 3), (lambda z: z, (1,))), _smooth,
                                               raises=ValueError),
}


# ---- rule language -------------------------------------------------------------------------------------------------
@functools.cache
def _act():
    """An MLP's relu op."""
    return next(op for op in mlp().ops if op.kind == "act")


def _env(**change):
    return replace(_op_env(_act(), [ONE]), **change)


def _weight_read():
    """The regime read of a linear's own weight, recorded."""
    op = next(op for op in mlp().ops if op.kind == "linear")
    env = replace(_op_env(op, [ONE]), p=semantics.rules.ParamScales(ONE, ONE, ONE), ctx=semantics._Recorder())
    return semantics._eval_Regime(lang.Regime(None, "weight"), env)


def _evaluated(evaluator, clean, faults, raises=ValueError, **env) -> tuple[Plant, ...]:
    """``evaluator(node, env)`` on the relu op, per fault node, against the ``clean`` node."""
    return tuple(Plant(lambda node=node: evaluator(node, _env(**env)), lambda: evaluator(clean, _env(**env)),
                       raises=raises) for node in faults)


def _regime_rules(forward):
    return semantics._regime_effects(RuleSet("planted", forward(), lang.Unit(), ()))


RULELANG = {
    "tensor_engine.rulelang.semantics:_one": guards(semantics._one, ([ONE], "x"), (([], "x"),)),
    "tensor_engine.rulelang.semantics:_scaled": guards(        # the claim's size coefficient is -1
        semantics._scaled, ([ONE], claims.BLOCK_SOFTMAX_WEIGHTS, "size", 0),
        (([ONE, ONE], claims.BLOCK_SOFTMAX_WEIGHTS, "size", 0),)),
    "tensor_engine.rulelang.semantics:_claim_combinations": _evaluated(
        semantics._claim_combinations, lang.claim("BLOCK_SOFTMAX_WEIGHTS", size=lang.Unit()),
        (lang.claim("BLOCK_SOFTMAX_WEIGHTS", size=lang.Cat(lang.Unit(), lang.Unit())),)),
    "tensor_engine.rulelang.semantics:_components": _evaluated(     # the fault's claim declares counts
        semantics._components, lang.claim("ACT_ABS_FORWARD", x=lang.Unit()), (lang.claim("ATTEND_MEAN_PLUS_NOISE"),)),
    "tensor_engine.rulelang.semantics:_eval_Term": _evaluated(semantics._eval_Term, lang.Term(lang.Unit(), 0),
                                                              (lang.Term(lang.Unit(), 1),)),
    "tensor_engine.rulelang.semantics:_eval_Times": (
        Plant(lambda: semantics._eval_Times(lang.Times(lang.Unit(), lang.Str("fn")), _env()),
              lambda: semantics._eval_Times(lang.Times(lang.Unit(), lang.Str("route_margin_exponent")),
                                            _env(assumptions=Assumptions)), raises=ValueError),),
    "tensor_engine.rulelang.semantics:_eval_Case": _evaluated(
        semantics._eval_Case, lang.Case(lang.Str("fn"), ((("relu",), lang.Unit()),)),
        (lang.Case(lang.Str("fn"), ((("tanh",), lang.Unit()),)),), raises=DerivationError),
    "tensor_engine.rulelang.semantics:_eval_Regime": (
        Plant(lambda: semantics._eval_Regime(lang.Regime(None, "weight"), _env(ctx=semantics._Recorder())),
              _weight_read, raises=DerivationError),      # the relu op has no parameter
        *_evaluated(semantics._eval_Regime, lang.Regime(0, "input"), (lang.Regime(3, "input"),),
                    raises=DerivationError, ctx=semantics._Recorder())),
    "tensor_engine.rulelang.semantics:_regime_effects": Plant(
        lambda: _regime_rules(lambda: lang.Regime(0, "input")),
        lambda: _regime_rules(lambda: lang.Do(lang.Regime(0, "input"), lang.Unit())), raises=ValueError),
}


# ---- concat and physical layouts -----------------------------------------------------------------------------------
def _parts(**dims):
    """A graph of linears of one input onto each of ``dims`` (name -> width power), and those parts."""
    graph = Graph()
    x = graph.input("x", graph.dim("in"), encoding="dense")
    return graph, [graph.linear(x, graph.dim(name, width=w), f"W_{name}") for name, w in dims.items()]


def _joined(out, along="features", **dims):
    """`Concat.concat` of ``dims``' parts onto ``out(graph, parts)``."""
    graph, parts = _parts(**dims)
    return Concat.concat(graph, parts, out(graph, parts), "joined", along)


def _one_part_twice():
    """A positions concat of one part with itself."""
    graph, (part,) = _parts(a=1)
    return Concat.concat(graph, [part, part], part.dims, "joined", "positions")


AXES = {"recorded": 2, "beyond": 3}


def _positions_joined(kind):
    """`_joined_axis` of a positions concat of two conv outputs (channels-first, placed alike); ``kind``: the second a
    linear's (placed tokens-first), both re-stored as (batch, hidden) with no position axis, or a recorded axis (their
    last, or one beyond their three)."""
    from tensor_engine.primitives.concat import _joined_axis, _rank
    g = Graph()
    x, n, kernel = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("kernel")
    parts = [g.conv(x, n, kernel, "C0"), g.linear(x, n, "W1") if kind == "placed apart" else g.conv(x, n, kernel, "C1")]
    if kind == "no positions":
        for i, part in enumerate(parts):
            parts[i] = g.reshape(part, part.dims, f"flat{i}")
            parts[i].producer.attrs.update(physical_shape=("batch", *part.dims), source_batch_axis=0)
    recorded = {"physical_axis": AXES[kind]} if kind in AXES else {}
    op = g._op(Concat.kind, tuple(parts), (n,), "cat", along="positions", **recorded).producer
    return _joined_axis(op, _rank(parts[0]))


def _both(width=1):
    return lambda graph, parts: (graph.dim("both", width=width),)


def _features():
    graph, parts = _parts(a=0, b=0)
    graph.loss(graph.linear(graph.concat(parts, (graph.dim("both"),), "both"), graph.dim("classes"), "W_out"),
               CROSS_ENTROPY)
    return graph


FEATURE_SIZES = {"in": 8, "a": 8, "b": 8, "both": 16, "classes": 3}


@functools.cache
def _concat_step(along: str):
    """`Concat.first_step`'s arguments in a first-step prediction of two feature parts of one scale, or of attention
    with a zero key and value slot appended along the positions."""
    graph, base = (_features(), FEATURE_SIZES) if along == "features" else (_attention_graph(zero_slot=True),
                                                                          ATTENTION_BASE)
    (args, _), *_ = calls(Concat, "first_step", lambda: predict(graph, ADAM, base, {}, 2, 3))    # the first concat's
    return args


def _concat_first_step(along, parts=lambda xs: xs):
    """`Concat.first_step` with its parts' statistics changed by ``parts``."""
    concat, op, xs, y, sc = _concat_step(along)
    return concat.first_step(op, parts(xs), y, sc)


def _concat_limit(along):
    """`Concat.limit` of the recorded op on a key part of 3 positions and a slot of 1, (B, P, head) each."""
    op = _concat_step(along)[1]
    nodes = [Node(Series.of(torch.ones(2, n, 8)), ("B", "P", *op.output.dims), (2, n, 8)) for n in (3, 1)]
    return Concat().limit(op, SimpleNamespace(tape=Tape(_layout())), nodes, None, "joined")


def _concat_shape(**sizes):
    op = _concat_step("features")[1]
    return Concat().validate_shape(op, SimpleNamespace(size=lambda d: (FEATURE_SIZES | sizes)[d.name]))


def _physical(index: int):
    return _physical_layout_cases()[index][1]


@functools.cache
def _physical_tensors():
    """`tests.tp_primitive_cases`' stored grid and unrecorded tensor of one feature, and its sizes."""
    graph = Graph()
    feature = graph.dim("feature")
    return _stored(("batch", feature, 3, 5), feature), _stored(None, feature), _extents(feature=2, taps=3), feature


def _grid(executed=False):
    """The stored grid's layout; ``executed``: checked against its executed shape."""
    grid, _, model, feature = _physical_tensors()
    return PhysicalLayout(grid, model, *((("batch", feature, 3, 5),) if executed else ()))


def _packed_layout():
    """The layout of a tensor whose feature and taps dims share one physical axis of 6 entries."""
    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    return PhysicalLayout(_stored(("batch", ("mul", feature, taps), 6), feature, taps), _extents(feature=2, taps=3))


def _bare(sized=False):
    """The unrecorded tensor's layout: none, or a (3, 5) grid of verified extents."""
    _, bare, model, feature = _physical_tensors()
    return PhysicalLayout(bare, model, *((("batch", feature, 3, 5), (2, 2, 3, 5)) if sized else ()))


def _zeros(*shape):
    return torch.zeros(shape, dtype=torch.float64)


CONCAT = {
    "tensor_engine.primitives.concat:Concat.concat": tuple(
        Plant(fault, clean, raises=raises) for fault, clean, raises in (
            (lambda: _joined(_both(), "diagonal", a=1, b=1), lambda: _joined(_both(), a=1, b=1), ValueError),
            (lambda: _joined(lambda graph, parts: parts[0].dims, "positions", a=1, b=1), _one_part_twice, ValueError),
            (lambda: _joined(lambda graph, parts: parts[0].dims, a=1, a2=1), lambda: _joined(_both(), a=1, b=1),
             DerivationError),
            (lambda: _joined(_both(width=0), a=1, b=1), lambda: _joined(_both(), a=1, b=1), ValueError))),
    "tensor_engine.primitives.concat:_joined_axis": (
        *guards(_positions_joined, ("clean",), [("placed apart",), ("no positions",)], raises=DerivationError),
        *guards(_positions_joined, ("recorded",), [("beyond",)], raises=DerivationError)),
    "tensor_engine.primitives.concat:Concat.limit": Plant(lambda: _concat_limit("features"),
                                                          lambda: _concat_limit("positions"), raises=LimitRefusal),
    "tensor_engine.primitives.concat:Concat.first_step": tuple(
        Plant(lambda p=parts: _concat_first_step("positions", p), lambda: _concat_first_step("positions"),
              raises=UnsupportedFirstStepError)
        for parts in (lambda xs: [replace(xs[0], positions=None), *xs[1:]], lambda xs: [xs[0], xs[0]])),
    "tensor_engine.primitives.concat:Concat._features_first_step": tuple(
        Plant(lambda p=parts: _concat_first_step("features", p), lambda: _concat_first_step("features"),
              raises=UnsupportedFirstStepError)
        for parts in (lambda xs: [xs[0], replace(xs[1], rms=2 * xs[1].rms)],
                      lambda xs: [xs[0], replace(xs[1], positions=xs[1].positions + 1)])),
    "tensor_engine.primitives.concat:Concat._features_first_step.<locals>.backward": Plant(
        lambda: _concat_first_step("features").backward(Stat(1.0, score_rows=ScoreRows(CAUSAL, 1.0))),
        lambda: _concat_first_step("features").backward(Stat(1.0)), raises=UnsupportedFirstStepError),
    "tensor_engine.physical_layout:PhysicalLayout.__init__": (
        Plant(_bare, _grid, raises=LimitRefusal),
        *(Plant(_physical(i), _grid, raises=ValueError) for i in range(2)),
        *(Plant(_physical(i), lambda: _grid(executed=True), raises=ValueError) for i in (2, 3))),
    "tensor_engine.physical_layout:PhysicalLayout.pack": tuple(
        Plant(_physical(i), lambda: _grid().pack(_zeros(2, 2, 3, 5)), raises=ValueError) for i in (4, 5)),
    "tensor_engine.physical_layout:PhysicalLayout.unpack": tuple(
        Plant(_physical(i), clean, raises=ValueError)
        for i, clean in ((6, lambda: _grid().unpack(_zeros(2, 2, 3, 5))),
                         (7, lambda: _packed_layout().unpack(_zeros(2, 6, 6))),
                         (8, lambda: _grid().unpack(_zeros(2, 2, 3, 5))))),
    "tensor_engine.physical_layout:PhysicalLayout.physical": tuple(
        Plant(_physical(i), lambda: _bare(sized=True).physical(_zeros(2, 15, 2)), raises=raises)
        for i, raises in ((9, LimitRefusal), (10, ValueError))),
}


# ---- exact LP certificates and uniqueness --------------------------------------------------------------------------
TINY = Fraction(1, 10**20)      # below a float's resolution of 1: rows a float solver reads as others
INFEASIBLE = [({0: Fraction(1)}, Fraction(-1)), ({0: Fraction(-1)}, Fraction(-1))]
UNIT = [({0: Fraction(1)}, Fraction(1))]
DEPENDENT = ([({0: Fraction(-1)}, Fraction(0)), ({0: Fraction(1001)}, Fraction(1001))], (), {0: Fraction(1)},
             [0.5, 1.5 / 1001])       # `tests.test_solve_lp.test_exact_dual_of_a_dependent_support_is_basic`
FREE_ROW = [*INFEASIBLE, ({}, Fraction(0))]     # a witness may add 0 <= 0 at any weight
# a <= 1 and a >= 1 - 2^-60: feasible, tight in floats, so only a balanced proposal, which no exact witness repairs
TIGHT = [({0: Fraction(1)}, Fraction(1)), ({0: Fraction(-1)}, Fraction(1, 2 ** 60) - 1)]
# a + b <= -1 and a + (1 + TINY) b >= 1: feasible, but infeasible in floats
FLOAT_INFEASIBLE = (({0: Fraction(1), 1: Fraction(1)}, Fraction(-1)), ({0: Fraction(-1), 1: -1 - TINY}, Fraction(-1)))


@functools.cache
def _chain():
    """The certificate of a <= 0, a + b <= 0 (`tests.test_uniqueness.test_a_chain_is_a_gauge`)."""
    return uq.analyse(_uniqueness_lp([A, B], [({A: 1}, 0), ({A: 1, B: 1}, 0)])).lp


def _proved(form, patch=None):
    space = uq.Space(_chain())
    with mock.patch.object(*patch) if patch else contextlib.nullcontext():
        return space.prove(form, ())


def _farkas(*added):
    return uq.Space(_chain())._farkas({}, list(added))


@functools.cache
def _tradeoff_args():
    """`_tradeoff`'s arguments in the analysis of a bounded choice (`tests.test_uniqueness`)."""
    choice = _uniqueness_lp([A, B], [({A: 1, B: 1}, 1), ({A: 1}, 1), ({B: 1}, 1), ({A: -1}, 1), ({B: -1}, 1)])
    (args, _), = calls(uq, "_tradeoff", lambda: uq.analyse(choice))
    return args


def _tradeoff(other_pivot=False):
    space, call, pivots, p, names = _tradeoff_args()
    return uq._tradeoff(space, call, pivots, 1 - p if other_pivot else p, names)


def _rounded_tradeoff(beaten: bool):
    """`_tradeoff` of a search whose float point is x* itself, so no piece of it lowers the pivot; ``beaten``: its
    exact point is the real one, else x* too (an upstream bug `_tradeoff` catches)."""
    search = uq.Space.search

    def rounded(space, *args):
        found = search(space, *args)
        return found and uq.Unproved(found.point if beaten else list(space.x), [float(value) for value in space.x])
    with mock.patch.object(uq.Space, "search", rounded):
        return uq._tradeoff(*_tradeoff_args())


LP = {
    "tensor_engine.lp:exact_dual": Plant(
        lambda: lp.exact_dual([({0: Fraction(1), 1: Fraction(1)}, Fraction(1))], (), {0: Fraction(1), 1: 1 + TINY},
                              [1.0]), lambda: lp.exact_dual(*DEPENDENT), raises=ValueError),
    "tensor_engine.lp:exact_dual.<locals>.basic_support": tuple(
        Plant(lambda m=multipliers: lp.exact_dual(UNIT, (), {0: Fraction(-1)}, m), lambda: lp.exact_dual(*DEPENDENT),
              raises=lp.Inexact) for multipliers in ([1.0], [0.0])),
    "tensor_engine.lp:farkas_support": guards(lp.farkas_support, (FREE_ROW, 1, {}, [0.0] * 3),
                                              ((FREE_ROW, 1, {}, [0.0, 0.0, -1.0]),)),
    "tensor_engine.lp:infeasibility_witness": tuple(
        Plant(lambda r=rows, n=n: lp.infeasibility_witness(r, n, {}),
              lambda: lp.infeasibility_witness(INFEASIBLE, 1, {}), raises=raises)
        for rows, n, raises in (((), 1, FeasibleRows), (UNIT, 1, FeasibleRows), (FLOAT_INFEASIBLE, 2, ValueError),
                                (TIGHT, 1, FeasibleRows))),
    "tensor_engine.lp:vertex": guards(lp.vertex, (UNIT, {}, [1.0]), (
        ((*UNIT, ({0: Fraction(1)}, 1 + TINY)), {}, [1.0]), ((*UNIT, ({0: Fraction(-1)}, Fraction(-2))), {}, [1.0]))),
    "tensor_engine.uniqueness:Space.prove": Plant(lambda: _proved({1: Fraction(1)}), lambda: _proved({0: Fraction(1)}),
                                                  raises=ValueError),
    "tensor_engine.uniqueness:Space._prove": (
        Plant(lambda: _proved({0: Fraction(1)}, (uq, "MAX_LPS", 0)), lambda: _proved({0: Fraction(1)}),
              raises=DerivationError),
        Plant(lambda: _proved({1: Fraction(1)}, (uq, "recession", raiser(lp.Inexact("planted")))),
              lambda: uq.Space(_chain()).search({1: Fraction(1)}, ()), raises=CertificateValidationError)),
    "tensor_engine.uniqueness:Space._farkas": tuple(
        Plant(lambda a=added: _farkas(*a), lambda c=clean: _farkas(c), raises=CertificateValidationError)
        for added, clean in (((), ({0: Fraction(-1)}, Fraction(-1))),       # the second pair's multipliers need repair
                             ((({0: Fraction(-1), 1: -1 - TINY}, Fraction(-1)),), ({0: -1 - TINY}, Fraction(-1))))),
    "tensor_engine.uniqueness:_tradeoff": (
        Plant(lambda: _tradeoff(other_pivot=True), _tradeoff, raises=ValueError),
        Plant(lambda: _rounded_tradeoff(beaten=False), lambda: _rounded_tradeoff(beaten=True), raises=ValueError)),
}


# ---- subleading orders, max norms, expand, exponents, index spaces, unit balls ---------------------------------------
def _clt(origin=Origin.CLT, floor=None):
    """A lead r^0 with a correction at r^-1/2 of ``origin``, above a ``floor`` order."""
    return Series({Fraction(0): Term(torch.ones(2), {}), Fraction(-1, 2): Term(torch.ones(2), {}, origin=origin)},
                  None if floor is None else Floor(Fraction(floor)))


def _truncated(ratios=(2.0,)):
    return subleading.rms_truncation(_clt(), ratios)


@functools.cache
def _tied_norm():
    """The tied embedding's two uses (`tests.test_dual_max_norm`)."""
    return param_geometry(deep_transformer(tied=True))["embed"].norm


def _within(thirds=False):
    uses = Dual().resolved(param_geometry(_packed(THIRDS))["bias"]).uses if thirds else _tied_norm().uses
    return max_norm.within_uses(uses, torch.ones(1, 6) if thirds else torch.ones(2, 5, dtype=torch.double))


def _planned(governs=True):
    max_norm.plan.cache_clear()         # an earlier caller's equal uses would answer from the cache, never running it
    return max_norm.plan(tuple(replace(use, governs=use.governs and governs) for use in _tied_norm().uses), 2, 5)


NORM_PAIR = tuple((ATOMS[name], (0, 3)) for name in sorted(ATOMS)[:2])
GRADIENT = torch.randn(2, 3, generator=torch.Generator().manual_seed(0), dtype=torch.double)


def _certified(gap=1e-6):
    return max_norm.certified(NORM_PAIR, GRADIENT, gap)


@functools.cache
def _expand_op():
    return next(op for op in _expand_graph().ops if op.kind == "expand")


def _copies(size):
    return expand.expand_copies(torch.ones(2, 1, 3), (None, 0), _expand_op().output.dims, lambda d: size)


def _crossed(link=True):
    """x + y of one dim, the sum's second input then swapped for a tensor of another dim (a builder refuses that)."""
    graph = Graph()
    a, b = graph.dim("a", width=1), graph.dim("b", width=1)
    x = graph.input("x", a, encoding="dense")
    total = graph.add(x, graph.input("y", a, encoding="dense"), "total")
    if link:
        total.producer.inputs = (x, graph.input("z", b, encoding="dense"))
    return spaces.index_spaces(graph)


SWEPT = [Mono.of(**{f"a{i}": 1}) for i in range(7)]
X, Y, Z = (Mono.of(**{axis: 1}) for axis in "xyz")
REST = {
    "tensor_engine.tp.subleading:_leading": guards(subleading._leading, (_clt(),), (
        (Series(floor=Floor(Fraction(0))),), (Series(),)), raises=SubleadingUndefined),
    "tensor_engine.tp.subleading:_clt_correction": guards(subleading._clt_correction, (_clt(),), (
        (_clt(floor="-1/2"),), (Series({Fraction(0): Term(torch.ones(2), {})}),), (_clt(Origin.ALGEBRAIC),)),
        raises=SubleadingUndefined),
    "tensor_engine.tp.subleading:rms_truncation": Plant(lambda: _truncated(ratios=(0.0,)), _truncated,
                                                        raises=ValueError),
    "tensor_engine.max_norm:plan": Plant(lambda: _planned(governs=False), _planned, raises=DerivationError),
    "tensor_engine.max_norm:within_uses": Plant(lambda: _within(thirds=True), _within,
                                                raises=UnsupportedMeasurementError),
    "tensor_engine.max_norm:rescaled": guards(max_norm.rescaled, (NORM_PAIR, torch.ones(2, 3)),
                                               (((), torch.ones(2, 3)),)),
    "tensor_engine.max_norm:certified": Plant(
        lambda: mock.patch.object(max_norm, "ITERATIONS", max_norm.CHECK)(_certified)(1e-15), _certified,
        raises=UnsupportedMeasurementError),
    "tensor_engine.primitives.expand:expand_copies": Plant(lambda: _copies(4), lambda: _copies(6), raises=ValueError),
    "tensor_engine.primitives.expand:placed_sources": guards(expand.placed_sources, (1, 2, (0,)), ((1, 3, (0,)),)),
    "tensor_engine.exponents:Envelope.kind": Plant(
        lambda: mono_max([mono_min([X, Y]), mono_min([X, Z]), mono_min([Y, Z])]).kind, lambda: mono_max([X, Y]).kind,
        raises=ValueError),
    "tensor_engine.exponents:leading": guards(leading, ([ONE, X], "size"), (([X, Y], "size"),),
                                              raises=DerivationError),
    "tensor_engine.exponents:normal": Plant(
        lambda: mono_max([mono_min([p, q]) for i, p in enumerate(SWEPT) for q in SWEPT[i + 1:]]),
        lambda: mono_max([mono_min(SWEPT[:2]), SWEPT[2]]), raises=ScaleTooComplex),
    "tensor_engine.tp.spaces:split": Plant(lambda: spaces.split(_graph(**{f"d{spaces.SPACE}2": 1}), {}),
                                           lambda: spaces.split(_graph(d=1), {"d": 4}), raises=LimitRefusal),
    "tensor_engine.tp.spaces:index_spaces": Plant(_crossed, lambda: _crossed(link=False), raises=LimitRefusal),
    "tensor_engine.tp.spaces:_substitute": guards(spaces._substitute, (_dims("a")[0], {"a": _dims("b")[0]}),
                                                  ((_dims("a")[0], {"a": None}),), raises=LimitRefusal),
    "tensor_engine.unit_ball:UnitBall.__post_init__": guards(UnitBall, ("entries",), (("cells",),)),
    "tensor_engine.unit_ball:UnitBall.of": guards(UnitBall.of, ("sign", False), (("nuclear", False),)),
}

def _role_destinations(cycle: bool) -> dict:
    """The MLP's first op's stream destinations; with ``cycle``, its consumer's output also consumed by itself."""
    g = mlp()
    structure = roles._RoleStructure(g)
    if cycle:
        consumer = structure.consumers[id(g.ops[0].output)][0][0]
        structure.consumers.setdefault(id(consumer.output), []).append((consumer, 0))
    return structure.destinations(g.ops[0])


ROLES = {"tensor_engine.roles:_RoleStructure.destinations.<locals>.visit": Plant(
    lambda: _role_destinations(True), lambda: _role_destinations(False), raises=ValueError)}

PLANTS = PROBES | RULES_DATA | UPDATE_NORMS | TAPE | RULELANG | CONCAT | LP | REST | ROLES
