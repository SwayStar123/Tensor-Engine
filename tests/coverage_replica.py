"""The release replicas' derivations (`tests/test_conformance_coverage_replica.py`,
`experiments/release/replica_gate.py`): each release model that is a frontier replica (`MODELS`) at its reduced form
(`experiments.models.frontier.REDUCED`: every sublayer kind of a block once), its derivation, and its sign reads' P_eff."""
import torch

from tensor_engine import ADAM, derive_for, finite_width, parameterize
from tensor_engine.frontend import trace
from tests import cached
from tests.known_misses import RELEASE_MODELS

DEPTH = {"depth": (2, 4, 8)}     # the stacks held at 2 blocks while width is measured
BATCH = 2       # the release example's sequences (`experiments.frontier_check.example`)
# the gate's examples, fewest tokens per step first (`experiments.release.replica_gate.chosen` measures on the first
# whose width sweep is past every located meeting); seq None: the replica's own, the release example
LATTICE = ({"batch": 2, "seq": 8}, {"batch": 2, "seq": 16}, {"batch": BATCH, "seq": None})


def _replicas() -> dict:
    from experiments.models.frontier import REDUCED
    return REDUCED


MODELS = tuple(model for model in RELEASE_MODELS if model in _replicas())  # the release models the gate measures


def _example_of(model: str, batch: int = BATCH, seq: int | None = None):
    return lambda module: (torch.randint(0, 256, (batch, seq or _replicas()[model].seq)),)


@cached.cache
def derived(model: str, batch: int = BATCH, seq: int | None = None):
    """``model``'s trace, derivation and rules on an example of ``batch`` sequences of ``seq`` positions (None: the
    replica's own; the defaults: the release example). Deterministic: every process derives the same."""
    replica = _replicas()[model]
    traced = trace(replica.build, _example_of(model, batch, seq), None, {"idx": "BT"}, axes=replica.trace_axes)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


@cached.cache
def declared(model: str, batch: int = BATCH, seq: int | None = None):
    """``model``'s derivation with every sign read's P_eff declared (`finite_width.declare`, damping 0: the sign limit)
    from its own counts at the measured builds (`counted`), under their laws' stated premises."""
    _, derivation, _ = derived(model, batch, seq)
    return finite_width.declare(derivation, ADAM, counted(model, batch, seq), damping=0.0)


def counted(model: str, batch: int = BATCH, seq: int | None = None) -> dict:
    """``model``'s sign reads' P_eff (`finite_width.counted`) at the builds width is measured on: each stack at
    `DEPTH`'s smallest."""
    _, derivation, _ = derived(model, batch, seq)
    return finite_width.counted(derivation, {axis: ratios[0] for axis, ratios in DEPTH.items()})
