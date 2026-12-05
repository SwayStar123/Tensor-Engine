"""Planted faults of the bound types' guards (`bound_types`, `desiderata`), the attainment reader's upper-only reading
and slot parse, the certificates' column constants, and the consumer-sum witness."""
from __future__ import annotations

import sys
from dataclasses import replace
from functools import cache
from unittest import mock

import tensor_engine.claims as claims
from tensor_engine import ADAM, Assumptions, derive_for
from tensor_engine.bound_types import Divisors, Lowered, lower
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.core import Bounds
from tensor_engine.claims.attainment import InitStructure, Unattained, _in_slot
from tensor_engine.claims.solver_certificates import _lean_columns
from tensor_engine.desiderata import Desideratum
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Affine, Mono
from tensor_engine.rulelang.lean import rule_sets
from tensor_engine.rulelang.semantics import check_requirement_sides
from tensor_engine.model_zoo.models import gated_residual, hourglass, mlp
from tensor_engine.onset import zero_at_init
from tests.plants import Plant, guards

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


def _requirement_sides(claim: str, bounds):
    """`check_requirement_sides` over the registry, with ``claim`` declared ``bounds`` (no side-declaring terms kind)."""
    with mock.patch.object(claims, claim, replace(getattr(claims, claim), bounds=bounds, terms_kind=None)):
        return check_requirement_sides(rule_sets())


PLANTS = {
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
