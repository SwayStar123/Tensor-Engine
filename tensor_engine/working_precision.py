"""The torch dtype a `grades.Formed` declaration names for a state's dtype: what the executors cast with."""
from __future__ import annotations

from .grades import Formed


def working_dtype(formed: Formed, state):
    """``state`` for `Formed.STATE`; otherwise the declared float wherever ``state`` has fewer bits (half, bfloat16,
    fp8: by width, as type promotion refuses fp8), else ``state``."""
    import torch
    if formed is Formed.STATE:
        return state
    floor = torch.float32 if formed is Formed.FLOAT32 else torch.float64
    return state if torch.finfo(state).bits >= torch.finfo(floor).bits else floor
