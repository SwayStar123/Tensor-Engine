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


def dtypes(kind: str) -> tuple:
    """The input dtypes a ``kind`` norm's default epsilon is determined at; refused for a kind torch gives none."""
    if kind not in _precisions():
        raise ValueError(f"a {kind} norm has no default epsilon in torch: give it an explicit one")
    return tuple(_precisions()[kind])


def default_eps(kind: str, dtype) -> float:
    """The epsilon a ``kind`` norm given none executes on a ``dtype`` input; refused where it is not determined."""
    import torch
    if dtype not in dtypes(kind):
        raise ValueError(f"the default epsilon a {kind} norm executes on {dtype} inputs is not determined: give the "
                         "norm an explicit epsilon")
    return torch.finfo(_precisions()[kind][dtype]).eps


def default_epses(kind: str) -> set[float]:
    """Every epsilon a ``kind`` norm given none executes, over the dtypes it is determined at."""
    return {default_eps(kind, dtype) for dtype in dtypes(kind)}
