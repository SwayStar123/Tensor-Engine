"""The graph deciders of stated premises (`tensor_engine.premise_decisions`): each on a graph refuting its premise and
on the same shape without the refuting structure."""
from unittest.mock import patch

from tensor_engine import ADAM, SHAMPOO, Sphere, derive_for, premise_decisions
from tensor_engine.assumptions import (ATTAINED_GATE_GRADIENT, CONTRACTION_PREMISE, Stated,
                                       consumer_sum_noncancellation)
from tensor_engine.calculus import CAPPED_RANK_GRADIENT, FULL_RANK_GRADIENT
from tensor_engine.errors import EngineBug
from tensor_engine.exponents import Mono
from tensor_engine.parts import GRADIENT_FREE_SLICE
from tensor_engine.provenance import NONCANCELLING
from tests import test_refuted_premises as dead, test_refuted_premises_frontend as slices
from tests import test_refuted_premises_optim as ranks
from tests.plants import Plant, guards
from tests.plants.premise_violations import cancelled
from tests.test_recurrence import _premise_graph, _times


def _rulings(premise: Stated, derive, optimizer=None):
    """The decider's rulings on ``derive()``'s derivation, made with that decider left out so its premise is still
    stated there."""
    decider, transform, _ = premise_decisions.DECIDERS[premise.name]
    others = {name: entry for name, entry in premise_decisions.DECIDERS.items() if name != premise.name}
    with patch.dict(premise_decisions.DECIDERS, others, clear=True):
        d = derive()
    statement = next(iter(premise_decisions._statements(d, premise.name)), premise)
    return decider(d, statement, optimizer) if transform else decider(d, statement)


def _plant(premise, fault, clean, optimizer=None, clean_optimizer=None) -> Plant:
    return Plant(lambda: _rulings(premise, fault, optimizer),
                 lambda: _rulings(premise, clean, clean_optimizer or optimizer),
                 fired=bool, silent=lambda rulings: not rulings)


def _register(premise):
    with patch.dict(premise_decisions.DECIDERS):
        return premise_decisions.decides(premise)(lambda d, statement: [])


def _capped(activation):
    return lambda: derive_for(ranks.chain(activation, uses=Mono.of(width=1)), ranks.CAPPED)


def _sliced(optimizer):
    return lambda: slices._fused(lambda b: b.detach(), optimizer)[0]


PLANTS = {
    "tensor_engine.premise_decisions:decides.<locals>.register": guards(
        _register, (Stated("a premise without a decider", "No decider is registered for it."),), [(NONCANCELLING,)],
        EngineBug),
    "tensor_engine.provenance:_cancelled_sums": _plant(
        NONCANCELLING, lambda: derive_for(cancelled(), ADAM), lambda: derive_for(cancelled(factor=-0.5), ADAM)),
    "tensor_engine.defn.scan:_expanding_erasures": _plant(
        CONTRACTION_PREMISE, lambda: derive_for(_premise_graph(key_map=_times(2.0, "k2"))[0], ADAM),
        lambda: derive_for(_premise_graph(key_map=lambda g, k: g.add(k, k, "kk"), beta=lambda g, b: b)[0], ADAM)),
    "tensor_engine.parts:_gradient_free_slices": _plant(
        GRADIENT_FREE_SLICE, _sliced(Sphere(ADAM)), _sliced(Sphere(ADAM, per="row")), Sphere(ADAM),
        Sphere(ADAM, per="row")),
    "tensor_engine.calculus:_spans_below_the_counted_rank": (
        _plant(FULL_RANK_GRADIENT, lambda: derive_for(ranks.chain(), SHAMPOO),
               lambda: derive_for(ranks.chain("tanh"), SHAMPOO), SHAMPOO),
        _plant(CAPPED_RANK_GRADIENT, _capped(None), _capped("tanh"), ranks.CAPPED)),
    "tensor_engine.constancy:_gradient_through_a_constant": _plant(
        consumer_sum_noncancellation(()), lambda: dead._derived(dead.DEAD["consumer sum"][0])[0],
        lambda: dead._derived(dead.LIVE["consumer sum"])[0]),
    "tensor_engine.constancy:_input_outside_its_range": _plant(
        ATTAINED_GATE_GRADIENT, lambda: dead._gated(25.0)[0], lambda: dead._gated(0.0)[0]),
}
