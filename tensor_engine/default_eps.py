"""The epsilon torch executes for a norm given none (attr ``default_eps``), by norm kind and input dtype."""
from __future__ import annotations

from functools import cache


@cache
def _precisions() -> dict:
    """Norm kind -> input dtype -> the dtype whose machine epsilon torch adds. Measured, not torch's documented
    `finfo(input dtype).eps`: `rms_norm` computes float16 and bfloat16 inputs in float32
    (`tests/test_default_eps.py` measures each entry on the installed torch)."""
    import torch
    return {"rms": {torch.float16: torch.float32, torch.bfloat16: torch.float32,
                    torch.float32: torch.float32, torch.float64: torch.float64}}


def _determined(kind: str) -> dict:
    if kind not in _precisions():
        raise ValueError(f"a {kind} norm has no default epsilon in torch: give it an explicit one")
    return _precisions()[kind]


def default_eps(kind: str, dtype) -> float:
    """The epsilon a ``kind`` norm given none executes on a ``dtype`` input; refused where it is not determined."""
    import torch
    precisions = _determined(kind)
    if dtype not in precisions:
        raise ValueError(f"the default epsilon a {kind} norm executes on {dtype} inputs is not determined: give the "
                         "norm an explicit epsilon")
    return torch.finfo(precisions[dtype]).eps


def largest_default_eps(kind: str) -> float:
    """The largest epsilon a ``kind`` norm given none executes, over the dtypes it is determined at."""
    return max(default_eps(kind, dtype) for dtype in _determined(kind))
