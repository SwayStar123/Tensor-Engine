"""P300's finite-width law for a sign step's first move of a matrix's own output (`verify/P300.md` (8), pro-answers
branch). For U = sign(G), G = DᵀX, fan-in n, the input columns x_j iid N(0, Σ) over the T in-batch rows and the
cotangents D independent of them, output i's mean-square move over the rows has expectation

    A_i² = (n tr Σ + (2/π) n (n − 1) ‖Σ d_i‖² / d_iᵀΣ d_i) / T      on the rows U moves, 0 on the rest.

`mean_square` estimates mean_i A_i² from one draw, unbiased under these premises, with no free constant (fan-in at
least MIN_FAN, else it raises); `law_check` compares it with the measured mean square."""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from tensor_engine.validate import Check

MIN_FAN = 7         # the leave-two-out inverse chi-square below has a finite variance from n - 2 > 4
BLOCK = 2 ** 22     # entries per block of the outputs' n x n pair sums (32 MiB of float64)


def mean_square(X: torch.Tensor, D: torch.Tensor, moved: torch.Tensor) -> float:
    """An unbiased estimate of mean_i A_i² from inputs ``X`` (T x n), output cotangents ``D`` (T x m) and the outputs
    U moves (``moved``, m: those with a cotangent; an output with none is a structural zero of U):
    tr Σ by the columns' squared norms; ‖Σd‖² / dΣd by the pairs j ≠ k, a_j a_k x_jᵀx_k (a = Xᵀd) over the other
    n − 2 columns' mean of a², times (n − 4)/(n − 2). The pair and the rest are independent and the rest's mean is
    dΣd χ²_(n−2)/(n − 2), whose inverse has mean (n − 2)/((n − 4) dΣd), so each term is unbiased."""
    rows, n = X.shape
    if n < MIN_FAN:
        raise ValueError(f"fan-in {n} < {MIN_FAN}: the law's estimate has no finite variance")
    C = X.T @ X
    C.fill_diagonal_(0)
    A = (D.T @ X)[moved]                            # row i: a = Xᵀd_i
    Q = (A ** 2).sum(1)
    ratio = 0.0
    chunk = max(1, BLOCK // n ** 2)
    for a, q in zip(A.split(chunk), Q.split(chunk)):
        a2 = a ** 2
        rest = q[:, None, None] - a2[:, :, None] - a2[:, None, :]
        rest.diagonal(dim1=1, dim2=2).fill_(1)       # j = k carries no pair (C's diagonal is 0)
        if not bool((rest > 0).all()):
            raise ValueError("an output's cotangent is read by two input columns only: no rest to scale by")
        ratio += float((a[:, :, None] * a[:, None, :] * C / rest).sum()) * (n - 2) / (n * (n - 1))
    ratio *= (n - 4) / (n - 2)
    coherent = 2 / math.pi * n * (n - 1) * ratio
    return (A.shape[0] * float((X ** 2).sum()) + coherent) / (rows * D.shape[1])


@dataclass(frozen=True)
class LawCheck(Check):
    correction: float = field(kw_only=True)     # the slope the executed step's departure from U adds (`law_check`)
    spread: float = field(kw_only=True)         # the most the gated error can sit from the pure-sign one (`law_check`)
    shapes: tuple = field(kw_only=True)         # (fan-in, outputs) per size


def law_check(name: str, x, measured, law, off, shapes: tuple = ()) -> LawCheck:
    """The measured RMS's slope over log sizes ``x`` against the law's, as mean squares: per size the log of the
    seeds' mean measured square over their mean predicted one (``measured``: RMS, ``law``: mean squares, sizes x
    seeds, paired by seed), its slope's standard error by the delta method over the seeds; RMS units (halved).
    ``off``: per size and seed, log of the executed update's output RMS over lr U's on the same kernels, so the
    measured square is U's times W = exp(2 off): the prediction is the law times W (signed: a uniform damping adds no
    slope), its added slope `correction`. Per size, W moves both logs within twice its seeds' range of off, so the
    gated error sits within `spread` = sum |w| range(off) of U's (the law null's statistic). A prediction that is not
    finite, or whose seeds' mean is not positive at a size, gives no slope: its engine slope is NaN."""
    M, law = np.asarray(measured, dtype=float) ** 2, np.asarray(law, dtype=float)
    off = np.broadcast_to(np.asarray(off, dtype=float), law.shape)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    slope = lambda v: float((w * np.log(v.mean(1))).sum()) / 2   # noqa: E731
    spread = float((np.abs(w) * (off.max(1) - off.min(1))).sum())
    if not (np.isfinite(law).all() and np.isfinite(off).all() and (law.mean(1) > 0).all()):
        return LawCheck("delta", name, math.nan, slope(M), math.nan, M.shape[1], correction=math.nan, spread=spread,
                        shapes=shapes)
    P = law * np.exp(2 * off)
    influence = (w[:, None] * (M / M.mean(1, keepdims=True) - P / P.mean(1, keepdims=True))).sum(0)
    return LawCheck("delta", name, slope(P), slope(M), float(influence.std(ddof=1) / math.sqrt(M.shape[1])) / 2,
                    M.shape[1], correction=slope(P) - slope(law), spread=spread, shapes=shapes)
