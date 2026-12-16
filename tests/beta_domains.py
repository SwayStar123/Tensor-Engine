"""Base betas inside a transform's beta domain and step bound (`calculus.check_betas`), for executing it in tests."""
from __future__ import annotations

from tensor_engine.calculus import check_betas, with_settings
from tensor_engine.torch_optim import DEFAULT_BETAS


def domain_betas(transform) -> tuple[float, float]:
    """`DEFAULT_BETAS`, with 1 - b2 divided by 10 until `check_betas` accepts them (a slow numerator moment, AdEMAMix's,
    needs b2 above its beta squared), read at full rank (an unresolved "auto" rank sets no beta); a transform refused at
    every such b2 raises."""
    b1, b2 = DEFAULT_BETAS
    transform = with_settings(transform, rank="full")
    for _ in range(8):
        try:
            check_betas(transform, (b1, b2), "W")
            return b1, b2
        except ValueError as refusal:
            last, b2 = refusal, 1 - (1 - b2) / 10
    raise ValueError(f"no b2 in [{DEFAULT_BETAS[1]}, 1) at b1 = {b1} passes check_betas for {transform}") from last
