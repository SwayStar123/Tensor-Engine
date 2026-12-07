"""The release replicas' derivations (`tests/test_conformance_coverage_replica.py`,
`experiments/release/replica_gate.py`): each release model that is a frontier replica (`MODELS`) at its reduced form
(`experiments.models.frontier.REDUCED`: every sublayer kind of a block once), its derivation, and its sign reads' P_eff."""
import torch

from tensor_engine import ADAM, derive_for, finite_width, parameterize
from tensor_engine.frontend import trace
from tests import cached
from tests.known_misses import RELEASE_MODELS

DEPTH = {"depth": (2, 4, 8)}     # the stacks held at 2 blocks while width is measured


def _replicas() -> dict:
    from experiments.models.frontier import REDUCED
    return REDUCED


MODELS = tuple(model for model in RELEASE_MODELS if model in _replicas())  # the release models the gate measures


def _example_of(model: str):
    return lambda module: (torch.randint(0, 256, (2, _replicas()[model].seq)),)


@cached.cache
def derived(model: str):
    """``model``'s trace, derivation and rules (deterministic: every process derives the same)."""
    replica = _replicas()[model]
    traced = trace(replica.build, _example_of(model), None, {"idx": "BT"}, axes=replica.trace_axes)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


@cached.cache
def declared(model: str):
    """``model``'s derivation with every sign read's P_eff declared (`finite_width.declare`, damping 0: the sign limit)
    from its own counts at the measured builds (`counted`), under their laws' stated premises."""
    _, derivation, _ = derived(model)
    return finite_width.declare(derivation, ADAM, counted(model), damping=0.0)


def counted(model: str) -> dict:
    """``model``'s sign reads' P_eff (`finite_width.counted`) at the builds width is measured on: each stack at
    `DEPTH`'s smallest."""
    _, derivation, _ = derived(model)
    return finite_width.counted(derivation, {axis: ratios[0] for axis, ratios in DEPTH.items()})
