"""The release models (`tests.known_misses.RELEASE_MODELS`): the demos' dense Llama and its GDN / KDA hybrids
(`demos.plan.VARIANTS`) at the proxy, as their predictions trace them, and the DeepSeek-V4.1 replica
(`models.frontier.REPLICAS`) along its trace axes; each traced, derived and rendered as the engine arm renders it
(`release.arms`: `MultiplierFree`, `engine_training`). ``cpu``: the sizes the executed checks run at
(`tests/test_release_checks.py`): the Llamas' layer patterns at small fixed dimensions (`CPU`); the replica is CPU-sized."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import torch

CPU = {"width": 32, "head_dim": 8, "vocab": 256, "seq": 16}    # 4 heads at the base width: GQA's kv heads (heads / 4)
REPLICA = "deepseek_v41"
REPLICA_SEQUENCES = 2


@dataclass(frozen=True)
class Release:
    build: Callable         # the module builder, keyword per traced axis
    example: Callable       # model -> example inputs
    traced: object
    derivation: object
    rules: dict


def names() -> tuple[str, ...]:
    from experiments.demos.plan import VARIANTS
    return (*(f"llama {variant}" for variant in VARIANTS), REPLICA)


def release(name: str, cpu: bool = False) -> Release:
    """``name``'s model traced, derived and rendered as released (expensive at full size: minutes, gigabytes)."""
    from experiments.release import arms
    from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, trace
    if name == REPLICA:
        from experiments.models.frontier import REPLICAS
        rep = REPLICAS[REPLICA]
        build = lambda **sizes: rep.build(**sizes)  # noqa: E731
        example = lambda model: (torch.randint(0, 256, (REPLICA_SEQUENCES, rep.seq)),)  # noqa: E731
        torch.manual_seed(0)
        # the batch / duration reference of `engine_training`'s rules: the traced step, one step's tokens
        traced = trace(build, example, None, {"idx": "BT"}, axes=rep.trace_axes,
                       scale_bases={"batch": REPLICA_SEQUENCES, "tokens": REPLICA_SEQUENCES * rep.seq})
        d = derive_for(traced.graph, ADAM)
        return Release(build, example, traced, d, parameterize(d, ADAM, MultiplierFree(),
                                                               training=arms.engine_training(d)))
    from experiments.demos.predictions import TRACE_SEQ, proxy_config
    cfg = proxy_config(name.removeprefix("llama "), seq=TRACE_SEQ)
    if cpu:
        cfg = replace(cfg, **CPU, trace_axes={"width": [CPU["width"], 2 * CPU["width"]]})
    return Release(*arms._builders(arms._engine_key(cfg)), *arms.derived(cfg))
