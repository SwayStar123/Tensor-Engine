"""Planted faults of the bound types' guards (`bound_types`, `desiderata`, `grad_reading`), eps sized on upper-only
readings a run reads, a step falling toward a reading's missing lower end, the attainment reader's upper-only reading
and slot parse, the certificates' column constants, and the consumer-sum witness."""
from __future__ import annotations

import sys
from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from unittest import mock

import tensor_engine.claims as claims
from tensor_engine import ADAM, Assumptions, derive_for
from tensor_engine.assumptions import Cause, GradientScale
from tensor_engine.bound_types import SIZING, Divisors, Lowered, lower, unmet
from tensor_engine.calculus import SHAMPOO2
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.attainment import InitStructure, Unattained, _in_slot
from tensor_engine.claims.core import Bounds
from tensor_engine.claims.solver_certificates import _lean_columns
from tensor_engine.desiderata import Desideratum
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Affine, Mono
from tensor_engine.grad_reading import GradReading
from tensor_engine.rulelang.lean import rule_sets
from tensor_engine.rulelang.semantics import check_requirement_sides
from tensor_engine.model_zoo.models import gated_residual, hourglass, mlp
from tensor_engine.onset import _step_order, orders, zero_at_init
from tensor_engine.param_geometry import param_geometry
from tensor_engine.solve import EpsState
from tensor_engine.validate import run_scales, upper_only_eps
from tests.plants import Plant, guards
from tests.test_damping import _zero_readout

WIDTH = Affine(Mono.of(width=1))
WITNESS = lower([WIDTH], "x read")
UPPER_ONLY = ONE + Mono.of(**{"?upper0": 1})       # `bound_types.UPPER_MARK`-tagged: an upper-only term


def _stored(value):
    Divisors()["x"] = value


def _desideratum(**fields):
    return Desideratum(**{"family": "non_lazy", "alternatives": (-WIDTH,), "why": "x read", "witness": WITNESS,
                          "form": lambda term: (-term,), **fields})


@cache
def _mlp_upper():
    """The MLP's first linear use and the reader of its claims' upper-only terms."""
    g = mlp()
    structure = InitStructure(g, *zero_at_init(g, set()))
    return g.ops[0], Unattained(g, lambda: structure)


def _upper(claim: str, direction: str):
    op, reader = _mlp_upper()
    return reader.upper(CLAIMS[claim], op, direction)


def _witnessed(graph, scale: str):
    """What the last `witness` call of the derivation's consumer-sum statement returned (a nested check, reached only
    through its caller). Its fire is a found witness (the sum is witnessed); its clean case none."""
    seen, previous = [], sys.getprofile()

    def profile(frame, event, value):
        if event == "return" and frame.f_code.co_qualname == "_state_consumer_sums.<locals>.witness":
            seen.append(value)
    sys.setprofile(profile)
    try:
        derive_for(graph, ADAM, Assumptions(gradient_scale=scale))
    finally:
        sys.setprofile(previous)
    return seen[-1]


# eps's readings by state (`solve.EpsReading.state`): an init reading only bounded above, a training one attained
INIT, TRAINING = GradientScale.INIT, GradientScale.TRAINING
AT_INIT, AT_TRAINING = EpsState("init", None, None, None, False), EpsState("training", None, None, None, False)
UPPER_INIT = {AT_INIT: [Bounds.UPPER], AT_TRAINING: [Bounds.EXACT]}
# short of `bound_types.SIZING` at the training scale and at onset step 2
SHORT = SimpleNamespace(eps_short=(AT_TRAINING, EpsState(None, 2, "aligned", None, False)))


def _sized(states) -> SimpleNamespace:
    """A parameter whose eps is sized on ``states`` (`solve.size_eps`)."""
    return SimpleNamespace(eps_short=tuple(unmet(states, SIZING)))


@cache
def _falling_step(knee: bool):
    """Shampoo2's W_r step at its upper-only step-2 gradient behind a zero-init readout (`tests.test_damping`): with
    its eps knee the sup over the interval, without one falling toward no lower end."""
    d = derive_for(_zero_readout(), SHAMPOO2)
    r = d.params["W_r"]
    g = orders(d, SHAMPOO2).at("grad", "W_r", 2)
    return _step_order(SHAMPOO2, r.param, param_geometry(d.graph)["W_r"], r.mu, g, SHAMPOO2.step_gradient(r),
                       r.eps_gradient if knee else None)


def _requirement_sides(claim: str, bounds):
    """`check_requirement_sides` over the registry, with ``claim`` declared ``bounds`` (no side-declaring terms kind)."""
    with mock.patch.object(claims, claim, replace(getattr(claims, claim), bounds=bounds, terms_kind=None)):
        return check_requirement_sides(rule_sets())


PLANTS = {
    # eps sized where a state the run reads has only upper readings (a lower one, placed reads, sizes it); a run
    # reads its gradient scale, init when measured before any step (`run_scales`), and each onset step it takes
    "tensor_engine.validate:upper_only_eps": (
        Plant(lambda: upper_only_eps(_sized(UPPER_INIT), {INIT}, 1),
              lambda: upper_only_eps(_sized({**UPPER_INIT, AT_INIT: [Bounds.UPPER, Bounds.LOWER]}), {INIT}, 1)),
        Plant(lambda: upper_only_eps(SHORT, {TRAINING}, 1), lambda: upper_only_eps(SHORT, {INIT}, 1)),
        Plant(lambda: upper_only_eps(SHORT, {INIT}, 2), lambda: upper_only_eps(SHORT, {INIT}, 1)),
        Plant(lambda: upper_only_eps(_sized(UPPER_INIT), run_scales(TRAINING, True), 1),
              lambda: upper_only_eps(_sized(UPPER_INIT), run_scales(TRAINING, False), 1))),
    # a stability requirement reading a lower bound: directly (residual_depth_bound as first declared) and through a
    # Let (the multi-stream residual's mixing term)
    "tensor_engine.rulelang.semantics:check_requirement_sides": tuple(
        Plant(lambda c=claim: _requirement_sides(c, Bounds.LOWER), lambda c=claim: _requirement_sides(c, Bounds.UPPER),
              fired=bool, silent=lambda found: found == [])
        for claim in ("RESIDUAL_DEPTH_BOUND", "HYPER_STREAM_DEVIATION")),
    "tensor_engine.bound_types:Divisors.__setitem__": guards(
        _stored, (lower([ONE], "divisor x"),), ((Affine(ONE),), (lower([ONE, Mono.of(width=1)], "divisor x"),)),
        DerivationError),
    "tensor_engine.bound_types:Lowered.__post_init__": guards(
        Lowered, ((ONE,), "x read", WITNESS.token), ((((ONE,), "x read", None),)), DerivationError),
    "tensor_engine.bound_types:lower": guards(lower, ([ONE], "x read", True), (([UPPER_ONLY], "x read", True),),
                                              DerivationError),
    "tensor_engine.claims.attainment:Unattained.upper": guards(
        _upper, ("selected_rms", "forward"), (("selected_rms", "nowhere"),), DerivationError),
    "tensor_engine.grad_reading:GradReading.__post_init__": guards(
        GradReading, (ONE, Bounds.UPPER, None, frozenset({Cause.UNATTAINED})),
        ((ONE, Bounds.EXACT, ONE), (ONE, Bounds.EXACT, None, frozenset({Cause.UNATTAINED})), (ONE, Bounds.UPPER),
         (ONE, Bounds.LOWER))),
    "tensor_engine.onset:_step_order": Plant(lambda: _falling_step(False), lambda: _falling_step(True),
                                             raises=DerivationError, slow=True),
    "tensor_engine.claims.attainment:_in_slot": Plant(lambda: _in_slot("in0: dx0"), lambda: _in_slot("x0")),
    "tensor_engine.claims.solver_certificates:_lean_columns": guards(
        _lean_columns, ("L", ["a", "b"]), (("L", ["a", "a"]), ("L", ["a»"])), ValueError),
    "tensor_engine.desiderata:Desideratum.__post_init__": (
        Plant(lambda: _desideratum(witness=None), _desideratum, raises=DerivationError),
        Plant(lambda: _desideratum(alternatives=(WIDTH,)), _desideratum, raises=DerivationError)),
    "tensor_engine.solve:_state_consumer_sums.<locals>.witness": (
        Plant(lambda: _witnessed(hourglass(), "init"), lambda: _witnessed(hourglass(), "training")),
        Plant(lambda: _witnessed(gated_residual(), "init"), lambda: _witnessed(gated_residual(), "training"))),
}
