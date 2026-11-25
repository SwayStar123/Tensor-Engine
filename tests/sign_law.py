"""P300's finite-width law for a sign step's first move of a matrix's own output (`verify/P300.md` (8), pro-answers
branch). For U = sign(G), G = DᵀX, fan-in n, the input columns x_j iid N(0, Σ) over the T in-batch rows and the
cotangents D independent of them, output i's mean-square move over the rows has expectation

    A_i² = (n tr Σ + (2/π) n (n − 1) ‖Σ d_i‖² / d_iᵀΣ d_i) / T      on the rows U moves, 0 on the rest.

`mean_square` estimates mean_i A_i² from one draw, unbiased under these premises, with no free constant (fan-in at
least MIN_FAN, else it raises); `law_check` compares it with the measured mean square, gated at the null's own
quantile (`LawNull`). `moves` and `premise_p` test the premise on the kernels themselves (exactly, by rotation)."""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from tensor_engine.validate import Check

MIN_FAN = 7         # the leave-two-out inverse chi-square below has a finite variance from n - 2 > 4
BLOCK = 2 ** 22     # entries per block of the outputs' n x n pair sums (32 MiB of float64)
MAX_FLIPS = 20      # `premise_p` enumerates 2^seeds sign patterns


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


def moves(X: torch.Tensor, D: torch.Tensor, gen: torch.Generator) -> tuple[float, float]:
    """U = sign(DᵀX)'s mean-square move of the outputs on ``X``, and the same on X Q for one Haar-random orthogonal Q
    (``gen``). Q keeps X Xᵀ, so the law's Σ; the premise (columns iid N(0, Σ), D independent of X) makes X and X Q
    exchangeable, so the two moves are too (`premise_p`)."""
    rows, n = X.shape
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=X.dtype))
    rotated = X @ (q * torch.sign(torch.diagonal(r)))
    return tuple(float((x @ torch.sign(D.T @ x).T).pow(2).sum()) / (rows * D.shape[1]) for x in (X, rotated))


def premise_p(x, actual, rotated) -> tuple[float, float]:
    """The premise's exact sign-flip test on the moves (`moves`: sizes x seeds, paired): each seed's slope of
    log(actual / rotated) over log sizes ``x`` (RMS units) is symmetric about 0 under the premise and independent over
    seeds (the sizes drawn independently), so its mean's two-sided p-value enumerates every sign pattern. Returns
    (that mean, p)."""
    if np.shape(actual)[1] > MAX_FLIPS:
        raise ValueError(f"{np.shape(actual)[1]} seeds: more than MAX_FLIPS = {MAX_FLIPS} sign patterns to enumerate")
    z = (_weights(x)[:, None] * np.log(np.asarray(actual) / np.asarray(rotated))).sum(0) / 2
    if not np.isfinite(z).all():
        raise ValueError("a move that is zero or not finite: no premise test")
    signs = 1 - 2 * ((np.arange(2 ** len(z))[:, None] >> np.arange(len(z))) & 1)
    flipped = np.abs(signs @ z)
    return float(z.mean()), float((flipped >= abs(z.sum()) * (1 - 1e-12)).mean())


def _weights(x):
    """Least-squares slope weights over ``x``."""
    return (x - x.mean()) / ((x - x.mean()) ** 2).sum()


def law_statistic(x, M, law) -> tuple[np.ndarray, np.ndarray]:
    """(slope error, se) of U's mean squares ``M`` against the law's (``...`` x sizes x seeds, paired by seed): per
    size the log of the seeds' mean, slope over log sizes ``x`` in RMS units (halved), se by the delta method."""
    w = _weights(x)
    error = (w * (np.log(M.mean(-1)) - np.log(law.mean(-1)))).sum(-1) / 2
    influence = (w[:, None] * (M / M.mean(-1, keepdims=True) - law / law.mean(-1, keepdims=True))).sum(-2)
    return error, influence.std(-1, ddof=1) / math.sqrt(M.shape[-1]) / 2


@dataclass(frozen=True)
class LawNull:
    """The LAW gate's null at one (shape, level): ``critical``, the |error| / se quantile at 1 - level on the law's own
    model; ``power``, the share of null draws with a planted gap whose critical x se is within the power target."""
    level: float
    critical: float
    power: float


@dataclass(frozen=True)
class LawCheck(Check):
    correction: float = field(kw_only=True)     # the slope the executed step's departure from U adds (`law_check`)
    shapes: tuple = field(kw_only=True)         # (fan-in, outputs) per size
    tokens: int = field(kw_only=True)           # the rows per step, the null's batch
    premise: tuple = field(kw_only=True)        # `premise_p` of U's move against its rotation's (() if not read)
    null: LawNull | None = field(kw_only=True, default=None)

    def margin(self, level: float, seeds: int | None = None) -> float:
        """The null's critical x se (`LawNull`: at this shape, level and seed count, not a Student t)."""
        if self.null is None or self.null.level != level or seeds not in (None, self.seeds):
            raise ValueError(f"{self.name}: no law null at level {level} and {seeds or self.seeds} seeds")
        return self.null.critical * self.se

    def seeds_needed(self, allowance: float, level: float) -> int | None:
        """None if the margin is within ``allowance``, else the seeds that bring it within at this spread and critical
        (approximate: the critical falls with the seeds)."""
        margin = self.margin(level)
        return None if margin <= allowance else math.ceil(self.seeds * (margin / allowance) ** 2)


def law_check(name: str, x, measured, law, off, shapes: tuple = (), tokens: int = 0, premise: tuple = ()) -> LawCheck:
    """U's measured RMS slope over log sizes ``x`` against the law's (`law_statistic`; ``measured``: RMS, ``law``: mean
    squares, sizes x seeds, paired by seed). ``off``: per size and seed, log of the executed update's output RMS over lr
    U's on the same kernels, so U's mean square is the measured one over exp(2 off) (the statistic the law null
    calibrates); `correction`: the slope the executed step's departure adds (signed: a uniform damping adds none). A
    law that is not finite, or whose seeds' mean is not positive at a size, gives no slope: its engine slope is NaN."""
    off = np.broadcast_to(np.asarray(off, dtype=float), np.shape(law))
    M, law = np.asarray(measured, dtype=float) ** 2 * np.exp(-2 * off), np.asarray(law, dtype=float)
    w = _weights(x)
    slope = lambda v: float((w * np.log(v.mean(1))).sum()) / 2   # noqa: E731
    fields = dict(shapes=shapes, tokens=tokens, premise=premise)
    if not (np.isfinite(law).all() and np.isfinite(off).all() and (law.mean(1) > 0).all()):
        return LawCheck("delta", name, math.nan, slope(M), math.nan, M.shape[1], correction=math.nan, **fields)
    _, se = law_statistic(x, M, law)
    return LawCheck("delta", name, slope(law), slope(M), float(se), M.shape[1],
                    correction=slope(law * np.exp(2 * off)) - slope(law), **fields)
