"""The release models' shipped derivations, as every release check reads them (`experiments/release/replica_gate.py`,
`tests/test_conformance_coverage_replica.py`, `tools.formalization_map.release_rules`): each release model
(`tests.known_misses.RELEASE_MODELS`) traced with its logits' cross-entropy and rendered as the engine arm runs it
(`arms.engine_training`, `MultiplierFree`), its build and example, and its sign reads' P_eff. The demos' dense Llama is
its proxy (as its predictions trace it), each frontier replica its reduced form (`experiments.models.frontier.REDUCED`:
every sublayer kind of a block once)."""
import torch

from tensor_engine import ADAM, MultiplierFree, derive_for, finite_width, parameterize
from tensor_engine.frontend import trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import AxisRatios
from tests import cached
from tests.known_misses import RELEASE_MODELS

DEPTH = {"depth": (2, 4, 8)}     # the stacks held at 2 blocks while width is measured


def _replicas() -> dict:
    from experiments.models.frontier import REDUCED
    return REDUCED


MODELS = RELEASE_MODELS
REPLICAS = tuple(model for model in MODELS if model in _replicas())     # the release models that are frontier replicas


def _proxy(model: str):
    """A non-replica release model's demo config at its proxy, as its predictions trace it."""
    from experiments.demos.predictions import TRACE_SEQ, proxy_config
    return proxy_config(model.removeprefix("llama "), seq=TRACE_SEQ)


def _executed(model: str) -> dict:
    """A replica's base along the training axes: its example's sequences per step and one step's tokens, the build the
    gate executes, so its counts are the run's and the shipped rules' batch and duration factors are 1 there."""
    sequences, seq = 2, _replicas()[model].seq
    return {"batch": sequences, "tokens": sequences * seq}


def build_of(model: str):
    if model in REPLICAS:
        return _replicas()[model].build
    from experiments.release import arms
    return arms._builders(arms._engine_key(_proxy(model)))[0]


def _example_of(model: str):
    if model in REPLICAS:
        return lambda module: (torch.randint(0, 256, (_executed(model)["batch"], _replicas()[model].seq)),)
    from experiments.release import arms
    return arms._builders(arms._engine_key(_proxy(model)))[1]


@cached.cache
def derived(model: str):
    """``model``'s trace, derivation and shipped rules (deterministic: every process derives the same)."""
    from experiments.release import arms
    if model not in REPLICAS:
        return arms.derived(_proxy(model))
    replica = _replicas()[model]
    torch.manual_seed(0)
    traced = trace(replica.build, _example_of(model), None, {"idx": "BT"}, axes=replica.trace_axes,
                   scale_bases=_executed(model), objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM, MultiplierFree(),
                                            training=arms.engine_training(derivation))


def ratios_of(model: str) -> dict:
    """The measured builds' ratios on the traced axes width is not measured along (`DEPTH`)."""
    axes = derived(model)[0].build_axes
    return {axis: ratios for axis, ratios in DEPTH.items() if axis in axes}


def held(model: str) -> AxisRatios:
    """The measured builds' ratios off width: each stack at its smallest, every other axis (batch and duration
    included) at its base."""
    traced = derived(model)[0]
    return AxisRatios({axis: ratios_of(model)[axis][0] if axis in ratios_of(model) else 1
                       for axis in traced.build_axes if axis != "width"})


@cached.cache
def declared(model: str):
    """``model``'s derivation with every sign read's P_eff declared (`finite_width.declare`, damping 0: the sign limit)
    from its own counts at the measured builds (`counted`), under their laws' stated premises."""
    _, derivation, _ = derived(model)
    return finite_width.declare(derivation, ADAM, counted(model), damping=0.0)


def counted(model: str) -> dict:
    """``model``'s sign reads' P_eff (`finite_width.counted`) at the builds width is measured on: each stack at its
    smallest (`ratios_of`)."""
    _, derivation, _ = derived(model)
    return finite_width.counted(derivation, {axis: ratios[0] for axis, ratios in ratios_of(model).items()})
