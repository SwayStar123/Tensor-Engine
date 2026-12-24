"""The torch dtype a `grades.Formed` declaration names for a state's dtype: what the executors cast with."""
from __future__ import annotations

from .grades import Formed


def working_dtype(formed: Formed, state):
    """``state`` for `Formed.STATE`; for `Formed.FLOAT32`, float32 wherever ``state`` has fewer bits (half, bfloat16,
    fp8: by width, as type promotion refuses fp8), else ``state``; bfloat16 for `Formed.BFLOAT16`. Anything else is
    refused."""
    import torch
    if formed is Formed.STATE:
        return state
    if formed is Formed.FLOAT32:
        return state if torch.finfo(state).bits >= 32 else torch.float32
    if formed is Formed.BFLOAT16:
        return torch.bfloat16
    raise ValueError(f"no working dtype is declared for {formed!r}")
