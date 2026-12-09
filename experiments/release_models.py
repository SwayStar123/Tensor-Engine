"""The release models experiments/release builds (`tests.known_misses.RELEASE_MODELS`, Kimi K3 aside): the demos'
dense Llama at the proxy (`demos.predictions.proxy_config`, as its predictions trace it) and the release's DeepSeek-V4.1
proxy (`release.sweep.base_config`), each traced, derived and rendered by the engine arm (`release.arms.derived`:
`MultiplierFree`, `engine_training`). V4.1 traces one sequence of V41_TRACE_SEQ positions, not eight of its 1024, which
exceed the 24 GB job (one of 1024 too; 512 peaks at 13 GiB): both top-k selectors still prune there, as at 1024.
``cpu``: the same configs at the executed checks' sizes (`CPU`), whose rules must equal the released ones
(`tests/test_release_checks.py`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Callable

V41 = "deepseek_v41"
V41_TRACE_SEQ = 512
CPU = {"width": 32, "vocab": 256}
CPU_ARCH = {"llama": {"head_dim": 8, "seq": 16}, "deepseek": {"seq": 64}}     # head_dim 8: 4 heads at the base width


@dataclass(frozen=True)
class Release:
    build: Callable         # the module builder, keyword per traced axis
    example: Callable       # model -> example inputs
    traced: object
    derivation: object
    rules: dict


def names() -> tuple[str, ...]:
    from experiments.demos.plan import VARIANTS
    return (*(f"llama {variant}" for variant in VARIANTS), V41)


def config(name: str, cpu: bool = False):
    """``name``'s engine-arm run config as released (``cpu``: at the CPU sizes, tracing the base width and twice)."""
    from experiments.release.config import RunConfig
    from experiments.release.sweep import PROTOCOL, base_config
    if name == V41:
        width, depth = PROTOCOL["proxy"]["deepseek"]
        run = base_config("small", "P", "deepseek", "engine", width, depth, 0.0, 1)
        reference = {**run["reference"], "trace_seqs": 1}
        cfg = RunConfig(**{**run, "name": name, "seq": V41_TRACE_SEQ, "reference": reference})
    else:
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        cfg = proxy_config(name.removeprefix("llama "), seq=TRACE_SEQ)
    if not cpu:
        return cfg
    reference = {key: value for key, value in cfg.reference.items() if key != "trace_seqs"}    # the default batch
    sizes = {**CPU, **CPU_ARCH[cfg.arch], "reference": reference}
    if cfg.arch == "deepseek":
        from experiments.models.deepseek import Dims
        sizes["dims"] = asdict(Dims(head_dim=8))
    return replace(cfg, **sizes, trace_axes={**cfg.trace_axes, "width": [CPU["width"], 2 * CPU["width"]]})


def release(name: str, cpu: bool = False) -> Release:
    """``name``'s model traced, derived and rendered as released (expensive at full size: minutes, gigabytes)."""
    return built(config(name, cpu))


def built(cfg) -> Release:
    """A run config's model traced, derived and rendered by the engine arm."""
    from experiments.release import arms
    return Release(*arms._builders(arms._engine_key(cfg)), *arms.derived(cfg))
