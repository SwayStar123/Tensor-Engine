"""The release models (`tests.known_misses.RELEASE_MODELS`) as experiments/release builds them: the demos' dense Llama
and its GDN / KDA hybrids at the proxy (`demos.predictions.proxy_config`, as their predictions trace them) and the
release's DeepSeek-V4.1 proxy (`release.sweep.base_config`), each traced, derived and rendered by the engine arm
(`release.arms.derived`: `MultiplierFree`, `engine_training`). V4.1 traces at sequence V41_TRACE_SEQ, not its 1024:
1024, 256 and 192 exceed the 24 GB job (128 peaks at 17 GiB). ``cpu``: the same configs at the executed checks' sizes
(`CPU`), whose rules must equal the released ones (`tests/test_release_checks.py`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Callable

V41 = "deepseek_v41"
V41_TRACE_SEQ = 128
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
    """``name``'s engine-arm run config as released (``cpu``: at the CPU sizes, its traced widths the base and twice)."""
    from experiments.release.config import RunConfig
    from experiments.release.sweep import PROTOCOL, base_config
    if name == V41:
        width, depth = PROTOCOL["proxy"]["deepseek"]
        cfg = RunConfig(**{**base_config("small", "P", "deepseek", "engine", width, depth, 0.0, 1), "name": name,
                           "seq": V41_TRACE_SEQ})
    else:
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        cfg = proxy_config(name.removeprefix("llama "), seq=TRACE_SEQ)
    if not cpu:
        return cfg
    sizes = {**CPU, **CPU_ARCH[cfg.arch]}
    if cfg.arch == "deepseek":
        from experiments.models.deepseek import Dims
        sizes["dims"] = asdict(Dims(head_dim=8))
    return replace(cfg, **sizes, trace_axes={**cfg.trace_axes, "width": [CPU["width"], 2 * CPU["width"]]})


def release(name: str, cpu: bool = False) -> Release:
    """``name``'s model traced, derived and rendered as released (expensive at full size: minutes, gigabytes)."""
    from experiments.release import arms
    cfg = config(name, cpu)
    return Release(*arms._builders(arms._engine_key(cfg)), *arms.derived(cfg))
