"""The demos' dense Llama and its GDN / KDA hybrids (`tests.known_misses.RELEASE_MODELS`) as experiments/release builds
them at the proxy (`demos.predictions.proxy_config`, as their predictions trace them), at the executed checks' CPU sizes
(`CPU`, tracing the base width and twice), traced, derived and rendered by the engine arm (`release.arms.derived`:
`MultiplierFree`, `engine_training`)."""
from __future__ import annotations

from dataclasses import dataclass, replace

CPU = {"width": 32, "vocab": 256, "head_dim": 8, "seq": 16}     # head_dim 8: 4 heads at the base width


@dataclass(frozen=True)
class Release:
    traced: object
    derivation: object
    rules: dict


def config(name: str):
    """``name``'s ("llama <variant>") engine-arm run config as released, at the CPU sizes."""
    from experiments.demos.predictions import TRACE_SEQ, proxy_config
    cfg = proxy_config(name.removeprefix("llama "), seq=TRACE_SEQ)
    reference = {key: value for key, value in cfg.reference.items() if key != "trace_seqs"}    # the default batch
    widths = [CPU["width"], 2 * CPU["width"]]
    return replace(cfg, **CPU, reference=reference, trace_axes={**cfg.trace_axes, "width": widths})


def release(cfg) -> Release:
    """``cfg``'s model traced, derived and rendered as released."""
    from experiments.release import arms
    return Release(*arms.derived(cfg))
