"""Planted faults of the bound types' guards (`bound_types`, `desiderata`), eps sizing's need of its readings' kinds
and a run's reading of the states short of it, the attainment reader's upper-only reading and slot parse, the
certificates' column constants, and the consumer-sum witness."""
from __future__ import annotations

import sys
from functools import cache
from types import SimpleNamespace

from tensor_engine import ADAM, Assumptions, derive_for
from tensor_engine.assumptions import GradientScale
from tensor_engine.bound_types import SIZING, Divisors, Lowered, lower, unmet
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.attainment import InitStructure, Unattained, _in_slot
from tensor_engine.claims.core import Bounds
from tensor_engine.claims.solver_certificates import _lean_columns
from tensor_engine.desiderata import Desideratum
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Affine, Mono
from tensor_engine.model_zoo.models import gated_residual, hourglass, mlp
from tensor_engine.onset import zero_at_init
from tensor_engine.solve import EpsState
from tensor_engine.validate import eps_short_read, run_scales
from tests.plants import Plant, guards

INIT, TRAINING = GradientScale.INIT, GradientScale.TRAINING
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
UPPER_INIT = {("init",): [Bounds.UPPER], ("training",): [Bounds.EXACT]}
# a parameter whose eps reads no attained or lower reading at the training scale and at onset step 2; one at init only
SHORT = SimpleNamespace(eps_short=(EpsState("training", None, None, None, False),
                                   EpsState(None, 2, "aligned", None, False)))
INIT_SHORT = SimpleNamespace(eps_short=(EpsState("init", None, None, None, False),))


def _short(fault, clean) -> Plant:
    return Plant(fault, clean, fired=bool, silent=lambda found: found == [])


PLANTS = {
    # eps sized where some state is read by upper bounds alone; a lower reading of that state (placed reads) sizes it
    "tensor_engine.bound_types:unmet": (
        _short(lambda: unmet(UPPER_INIT, SIZING),
               lambda: unmet({**UPPER_INIT, ("init",): [Bounds.UPPER, Bounds.LOWER]}, SIZING)),
        _short(lambda: unmet({("init",): [Bounds.UPPER]}, SIZING), lambda: unmet({("init",): [Bounds.EXACT]}, SIZING))),
    # a run reads a short state at its gradient scale or an onset step it takes; an init run of one step reads neither
    "tensor_engine.validate:eps_short_read": (
        _short(lambda: eps_short_read(SHORT, {TRAINING}, 1), lambda: eps_short_read(SHORT, {INIT}, 1)),
        _short(lambda: eps_short_read(SHORT, {INIT}, 2), lambda: eps_short_read(SHORT, {INIT}, 1))),
    # a training-scale run measured before any step meets the init gradient
    "tensor_engine.validate:run_scales": _short(lambda: eps_short_read(INIT_SHORT, run_scales(TRAINING, True), 1),
                                                lambda: eps_short_read(INIT_SHORT, run_scales(TRAINING, False), 1)),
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
