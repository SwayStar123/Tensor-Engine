"""P300's finite-width law for a sign step's first move of a matrix's own output (`verify/P300.md` (8), pro-answers
branch). For U = sign(G), G = DᵀX, fan-in n, the input columns x_j iid N(0, Σ) over the T in-batch rows and the
cotangents D independent of them, output i's mean-square move over the rows has expectation

    A_i² = (n tr Σ + (2/π) n (n − 1) ‖Σ d_i‖² / d_iᵀΣ d_i) / T      on the rows U moves, 0 on the rest.

`mean_square` estimates mean_i A_i² from one draw, unbiased under these premises, with no free constant (fan-in at
least MIN_FAN, else it raises); `fourth_moment` reads the input premise on the same draw; `law_check` compares the law
with the measured mean square, gated at its null's own quantile (`Null`)."""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from tensor_engine.validate import Check

MIN_FAN = 7         # the leave-two-out inverse chi-square below has a finite variance from n - 2 > 4
BLOCK = 2 ** 22     # entries per block of the outputs' n x n pair sums (32 MiB of float64)
SERIES_SHARE = 0.5  # an output whose largest pair share of its a² is below this sums its pairs as a geometric series
SERIES_TOL = 1e-13  # the series' truncation bound on the mean square, relative to its diagonal term
EXPECTED_TAIL = 20  # a null quantile at level l needs this many draws beyond it: at least EXPECTED_TAIL / l draws


def _pair_sums(X: torch.Tensor, A: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Per row a of ``A`` (q = its ``Q``): the sum over pairs j ≠ k of a_j a_k x_jᵀx_k / (q − a_j² − a_k²). With
    b = a/√q and ρ the largest b_j² + b_k², 1/(1 − b_j² − b_k²) is a geometric series: rows with ρ < SERIES_SHARE sum
    it to a bound below SERIES_TOL as Gram products of z_r = X(b ∘ b^{2r}) (matrix products, O(T n) per row and term);
    the rest exactly by blocks of n x n pair terms."""
    n = X.shape[1]
    norms = (X ** 2).sum(0)
    B = A / Q.sqrt()[:, None]
    b2 = B ** 2
    share = b2.topk(2, dim=1).values.sum(1)
    out = torch.empty(len(A), dtype=A.dtype)
    series = share < SERIES_SHARE
    if bool(series.any()):
        Bs, b2s, rho = B[series], b2[series], float(share[series].max())
        scale = float(((Bs.abs() * norms.sqrt()).sum(1) ** 2).sum())      # sum |b_j b_k| |x_jᵀx_k| by Cauchy-Schwarz
        target = SERIES_TOL * math.pi / (2 * (n - 4)) * float(norms.sum()) * len(Bs)
        terms = max(0, math.ceil(math.log(target * (1 - rho) / scale) / math.log(rho))) if rho > 0 else 0
        weights = torch.tensor([[math.comb(r + t, r) if r + t <= terms else 0 for t in range(terms + 1)]
                                for r in range(terms + 1)], dtype=A.dtype)
        sums, block = [], max(1, BLOCK // ((terms + 1) * len(X)))
        for b, c in zip(Bs.split(block), b2s.split(block)):
            Z = torch.stack([(b * c ** r) @ X.T for r in range(terms + 1)])           # (r, row, T)
            diagonal = (c * norms * sum((2 * c) ** p for p in range(terms + 1))).sum(1)
            sums.append((torch.einsum("rit,sit->irs", Z, Z) * weights).sum((1, 2)) - diagonal)
        out[series] = torch.cat(sums)
    exact = (~series).nonzero().flatten()
    if not len(exact):
        return out
    C = X.T @ X
    C.fill_diagonal_(0)
    for rows in exact.split(max(1, BLOCK // n ** 2)):
        a, q = A[rows], Q[rows]
        a2 = a ** 2
        rest = q[:, None, None] - a2[:, :, None] - a2[:, None, :]
        rest.diagonal(dim1=1, dim2=2).fill_(1)       # j = k carries no pair (C's diagonal is 0)
        if not bool((rest > 0).all()):
            raise ValueError("an output's cotangent is read by two input columns only: no rest to scale by")
        out[rows] = (a[:, :, None] * a[:, None, :] * C / rest).sum((1, 2))
    return out


def mean_square(X: torch.Tensor, D: torch.Tensor, moved: torch.Tensor) -> float:
    """An unbiased estimate of mean_i A_i² from inputs ``X`` (T x n), output cotangents ``D`` (T x m) and the outputs
    U moves (``moved``, m: those with a cotangent; an output with none is a structural zero of U):
    tr Σ by the columns' squared norms; ‖Σd‖² / dΣd by the pairs j ≠ k, a_j a_k x_jᵀx_k (a = Xᵀd) over the other
    n − 2 columns' mean of a², times (n − 4)/(n − 2) (`_pair_sums`). The pair and the rest are independent and the
    rest's mean is dΣd χ²_(n−2)/(n − 2), whose inverse has mean (n − 2)/((n − 4) dΣd), so each term is unbiased."""
    rows, n = X.shape
    if n < MIN_FAN:
        raise ValueError(f"fan-in {n} < {MIN_FAN}: the law's estimate has no finite variance")
    A = (D.T @ X)[moved]                            # row i: a = Xᵀd_i
    coherent = 2 / math.pi * (n - 4) * float(_pair_sums(X, A, (A ** 2).sum(1)).sum())
    return (A.shape[0] * float((X ** 2).sum()) + coherent) / (rows * D.shape[1])


def fourth_moment(X: torch.Tensor, D: torch.Tensor, moved: torch.Tensor) -> float:
    """The law's input premise read on one draw: a = Xᵀd iid Gaussian over the fan-in n (columns iid N(0, Σ), d
    independent of them), so n Σa⁴/(Σa²)² has mean 3n/(n + 2) exactly (a²/Σa² is Dirichlet(1/2)). Its mean over the
    moved outputs less that (columns of unequal Σ, a scale mixture, raise it)."""
    n = X.shape[1]
    a2 = (D.T @ X)[moved] ** 2
    return float((n * (a2 ** 2).sum(1) / a2.sum(1) ** 2).mean()) - 3 * n / (n + 2)


def statistic(x, M, law) -> tuple:
    """(U's slope, the law's slope, se) over the trailing (sizes, seeds) axes of mean squares ``M`` and ``law``
    (paired by seed; leading axes: resamples): per size the log of the seeds' mean, the slope over log sizes ``x``,
    its standard error by the delta method over the seeds; RMS units (halved)."""
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    m, lm = M.mean(-1), law.mean(-1)
    influence = (w[:, None] * (M / m[..., None] - law / lm[..., None])).sum(-2)
    se = influence.std(-1, ddof=1) / math.sqrt(M.shape[-1]) / 2
    return (w * np.log(m)).sum(-1) / 2, (w * np.log(lm)).sum(-1) / 2, se


def studentized(values) -> np.ndarray:
    """The premise statistic over the trailing (sizes, seeds) axes of `fourth_moment` reads: their mean over its
    standard error (its null mean is 0 at every size)."""
    flat = values.reshape(*values.shape[:-2], -1)
    return flat.mean(-1) / (flat.std(-1, ddof=1) / math.sqrt(flat.shape[-1]))


@dataclass(frozen=True)
class Null:
    """A LAW row's null at its shape and seed count (the law's own model): sorted |studentized| law errors and
    premise statistics over resamples, and whether its gate powers the shape (`powered`, with an estimate of the
    seeds it needs where it does not)."""
    law: np.ndarray
    premise: np.ndarray
    powered: bool
    needs: int | None

    def quantile(self, kind: str, level: float) -> float:
        draws = getattr(self, kind)
        if len(draws) < EXPECTED_TAIL / level:      # (the tail is as good as the pool the resamples bootstrap)
            raise ValueError(f"{len(draws)} null draws do not reach level {level:.2e}")
        return float(np.quantile(draws, 1 - level))


@dataclass(frozen=True)
class LawCheck(Check):
    correction: float = field(kw_only=True)     # the slope the executed step's departure from U adds (`law_check`)
    shapes: tuple = field(kw_only=True)         # (fan-in, outputs) per size
    premise: float = field(kw_only=True)        # `studentized` premise statistic of the row's draws
    null: Null | None = field(kw_only=True, default=None, compare=False, repr=False)

    def margin(self, level: float, seeds: int | None = None) -> float:
        """The null's own quantile of the studentized error at ``level`` times se (its seed count only)."""
        self._require_calibrated()
        if self.null is None:
            raise ValueError(f"{self.name}: no null attached, so no gate")
        if seeds not in (None, self.seeds):
            raise ValueError(f"{self.name}: its null holds at {self.seeds} seeds only")
        return self.null.quantile("law", level) * self.se

    def seeds_needed(self, allowance: float, level: float) -> int | None:
        """None where the null powers the row's shape and its margin is within ``allowance``; else an approximate
        count: the larger of the shape's and the row's margin scaled by 1/√seeds (the quantile falls with seeds too)."""
        if self.null.powered and self.margin(level) <= allowance:
            return None
        return max(self.null.needs or 0, math.ceil(self.seeds * (self.margin(level) / allowance) ** 2), self.seeds + 1)

    def premise_failure(self, level: float) -> str | None:
        """Why the row's input premise fails at its null's quantile (a second gate per row, outside `n_tests`)."""
        if self.null is None:
            raise ValueError(f"{self.name}: no null attached, so no premise gate")
        if abs(self.premise) <= self.null.quantile("premise", level):
            return None
        return (f"premise: the law's input premise (a = Xᵀd iid Gaussian over the fan-in) fails, excess fourth "
                f"moment {self.premise:+.1f} se from 0")


def law_check(name: str, x, measured, law, off, premise, shapes: tuple = ()) -> LawCheck:
    """U's measured RMS slope over log sizes ``x`` against the law's (`statistic`; ``measured``: RMS, ``law``: mean
    squares, sizes x seeds, paired by seed). ``off``: per size and seed, log of the executed update's output RMS over
    lr U's on the same kernels, so U's mean square is the measured one over exp(2 off); `correction`: the slope the
    executed step's departure adds (signed: a uniform damping adds none). ``premise``: `fourth_moment` per size and
    seed. A law that is not finite, or whose seeds' mean is not positive at a size, gives no slope: its engine slope
    is NaN."""
    off = np.broadcast_to(np.asarray(off, dtype=float), np.shape(law))
    M, law = np.asarray(measured, dtype=float) ** 2 * np.exp(-2 * off), np.asarray(law, dtype=float)
    premise = float(studentized(np.asarray(premise, dtype=float)))
    if not (np.isfinite(law).all() and np.isfinite(off).all() and (law.mean(1) > 0).all()):
        w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
        return LawCheck("delta", name, math.nan, float((w * np.log(M.mean(1))).sum()) / 2, math.nan, M.shape[1],
                        correction=math.nan, shapes=shapes, premise=premise)
    slope, engine, se = statistic(x, M, law)
    damped = statistic(x, law * np.exp(2 * off), law)[0]
    return LawCheck("delta", name, float(engine), float(slope), float(se), M.shape[1],
                    correction=float(damped - engine), shapes=shapes, premise=premise)
