"""Exact emulation of recursive summation with every partial sum rounded to a low-precision format."""
from __future__ import annotations

import torch

from tensor_engine.formats import BF16, FP16, FP32, FP64
from tensor_engine.precision.rounding import stochastic_round

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
FORMAT_OF = {torch.float64: FP64, torch.float32: FP32, torch.bfloat16: BF16, torch.float16: FP16}


def rounded(v: torch.Tensor, dtype: torch.dtype, stochastic: bool, generator: torch.Generator) -> torch.Tensor:
    """float64 ``v`` rounded to ``dtype``: to nearest (torch's cast), or stochastically (the shipped
    `precision.rounding.stochastic_round`: mode 1, `docs/papers/connolly_higham_mary.md`)."""
    if not stochastic:
        return v.to(dtype)
    return stochastic_round(v, FORMAT_OF[dtype], generator).to(dtype)


def recursive_sum(terms: torch.Tensor, dtype: torch.dtype, stochastic: bool = False, seed: int = 0) -> torch.Tensor:
    """Sum each row of float64 ``terms`` (rows, K) left to right, rounding every partial sum to ``dtype``. Each
    addition is formed in float64 first (relative error <= 2^-53), so it differs from one correctly rounded addition
    only when the float64 sum lies within 2^-53 (relative) of a tie of ``dtype`` (double rounding)."""
    generator = torch.Generator().manual_seed(seed)
    total = rounded(terms[:, 0], dtype, stochastic, generator)
    for j in range(1, terms.shape[1]):
        total = rounded(total.double() + terms[:, j], dtype, stochastic, generator)
    return total.double()


def relative_rms_error(terms: torch.Tensor, dtype: torch.dtype, stochastic: bool = False, seed: int = 0) -> float:
    """rms(computed - exact) / rms(exact) over the rows (rms over rows, not per row: a per-row ratio has a heavy
    tail where a mean-zero sum is near zero)."""
    exact = terms.sum(1)
    error = recursive_sum(terms, dtype, stochastic, seed) - exact
    return float(error.pow(2).mean().sqrt() / exact.pow(2).mean().sqrt())
