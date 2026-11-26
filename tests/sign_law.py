"""P300's finite-width law for a sign step's first move of a matrix's own output (`verify/P300.md` (8), pro-answers
branch). For U = sign(G), G = DᵀX, fan-in n, the input columns x_j iid N(0, Σ) over the T in-batch rows and the
cotangents D independent of them, output i's mean-square move over the rows has expectation

    A_i² = (n tr Σ + (2/π) n (n − 1) ‖Σ d_i‖² / d_iᵀΣ d_i) / T      on the rows U moves, 0 on the rest.

`mean_square` estimates mean_i A_i² from one draw, unbiased under these premises, with no free constant (fan-in at
least MIN_FAN, else it raises); `law_check` compares it with the measured mean square, gated at the row's own null
(`row_null`: rotations of its inputs at its own cotangents, exact under the premise). `moves` and `premise_p` test
the premise on the kernels themselves (exactly, by rotation)."""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from tensor_engine.validate import Check

MIN_FAN = 7         # the leave-two-out inverse chi-square below has a finite variance from n - 2 > 4
BLOCK = 2 ** 22     # entries per block of the outputs' n x n pair sums (32 MiB of float64)
MAX_FLIPS = 20      # `premise_p` enumerates 2^seeds sign patterns up to this many seeds, else draws FLIPS of them
FLIPS = 2 ** 16
SERIES_TOL = 1e-13  # `_pair_sums`' series stops where its remainder bound is this share of the absolute pair sum
SERIES_TERMS = 40   # beyond this many terms (rho above ~0.47) the pair sums run the direct loop


def _pair_sums(A: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Per output (row a of ``A``, q = |a|²), S = Σ_{j≠k} a_j a_k C_jk / (q − a_j² − a_k²) (``C``'s diagonal is 0).
    With s = a²/q and rho the largest s_j + s_k over j ≠ k (below 1): 1/(q − u) = (1/q) Σ_p (s_j + s_k)^p, so S is a
    sum of matrix products (a s^l)ᵀ C (a s^(p−l)), its remainder after P terms at most rho^P / (1 − rho) times
    (1/q) Σ|a_j a_k C_jk|; past SERIES_TERMS terms, the direct loop. Both run in blocks of outputs (BLOCK)."""
    n = A.shape[1]
    q = (A ** 2).sum(1)
    if not bool((q > 0).all()):
        raise ValueError("an output U moves has no cotangent read by its inputs")
    s = A ** 2 / q[:, None]
    top = s.topk(min(2, n), dim=1).values.sum(1)
    rho = float(top.max())
    terms = SERIES_TERMS + 1 if rho >= 1 else math.ceil(math.log(SERIES_TOL * (1 - rho)) / math.log(rho)) \
        if rho > 0 else 1
    if terms <= SERIES_TERMS:
        out = []
        for a, sa, qa in zip(*(v.split(max(1, BLOCK // (2 * terms * n))) for v in (A, s, q))):
            powers = [a]
            for _ in range(terms - 1):
                powers.append(powers[-1] * sa)
            products = [b @ C for b in powers]
            out.append(sum(math.comb(p, l) * (products[l] * powers[p - l]).sum(1)
                           for p in range(terms) for l in range(p + 1)) / qa)
        return torch.cat(out)
    out = []
    for a, qa in zip(A.split(max(1, BLOCK // n ** 2)), q.split(max(1, BLOCK // n ** 2))):
        a2 = a ** 2
        rest = qa[:, None, None] - a2[:, :, None] - a2[:, None, :]
        rest.diagonal(dim1=1, dim2=2).fill_(1)       # j = k carries no pair (C's diagonal is 0)
        if not bool((rest > 0).all()):
            raise ValueError("an output's cotangent is read by two input columns only: no rest to scale by")
        out.append((a[:, :, None] * a[:, None, :] * C / rest).sum((1, 2)))
    return torch.cat(out)


def mean_square(X: torch.Tensor, D: torch.Tensor, moved: torch.Tensor) -> float:
    """An unbiased estimate of mean_i A_i² from inputs ``X`` (T x n), output cotangents ``D`` (T x m) and the outputs
    U moves (``moved``, m: those with a cotangent; an output with none is a structural zero of U):
    tr Σ by the columns' squared norms; ‖Σd‖² / dΣd by the pairs j ≠ k, a_j a_k x_jᵀx_k (a = Xᵀd) over the other
    n − 2 columns' mean of a² (`_pair_sums`), times (n − 4)/(n − 2). The pair and the rest are independent and the
    rest's mean is dΣd χ²_(n−2)/(n − 2), whose inverse has mean (n − 2)/((n − 4) dΣd), so each term is unbiased."""
    rows, n = X.shape
    if n < MIN_FAN:
        raise ValueError(f"fan-in {n} < {MIN_FAN}: the law's estimate has no finite variance")
    C = X.T @ X
    C.fill_diagonal_(0)
    A = (D.T @ X)[moved]                            # row i: a = Xᵀd_i
    ratio = float(_pair_sums(A, C).sum()) * (n - 4) / (n * (n - 1))
    coherent = 2 / math.pi * n * (n - 1) * ratio
    return (A.shape[0] * float((X ** 2).sum()) + coherent) / (rows * D.shape[1])


def rotated(X: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """X Q for a Haar-random orthogonal Q (``gen``): through X's thin SVD, X Q = U S (Qᵀ V)ᵀ, and Qᵀ V is a Haar-random
    orthonormal frame of rank(X) columns, so only that frame is drawn. It keeps X Xᵀ, so the law's Σ."""
    u, sv, vh = torch.linalg.svd(X, full_matrices=False)
    q, r = torch.linalg.qr(torch.randn(X.shape[1], len(sv), generator=gen, dtype=X.dtype))
    return (u * sv) @ (q * torch.sign(torch.diagonal(r))).T


def move(X: torch.Tensor, D: torch.Tensor) -> float:
    """U = sign(DᵀX)'s mean-square move of the outputs on ``X``."""
    return float((X @ torch.sign(D.T @ X).T).pow(2).sum()) / (X.shape[0] * D.shape[1])


def null_draws(X: torch.Tensor, D: torch.Tensor, moved: torch.Tensor, gen: torch.Generator, draws: int) -> np.ndarray:
    """``draws`` rows (U's move, `mean_square`) on rotations of ``X`` (`rotated`): under the premise X's law given X Xᵀ
    is its rotations', so these draw the row's operating law at its own cotangents and Gram, the null of `row_null`."""
    return np.array([(move(x, D), mean_square(x, D, moved)) for x in (rotated(X, gen) for _ in range(draws))])


def moves(X: torch.Tensor, D: torch.Tensor, gen: torch.Generator) -> tuple[float, float]:
    """U's move on ``X`` and on one rotation of it (`rotated`): exchangeable under the premise (`premise_p`)."""
    return move(X, D), move(rotated(X, gen), D)


def premise_p(x, actual, rotated_moves, seed: int = 0) -> tuple[float, float]:
    """The premise's sign-flip test on the moves (`moves`: sizes x seeds, paired): each seed's slope of
    log(actual / rotated) over log sizes ``x`` (RMS units) is symmetric about 0 under the premise given every cell's
    Gram and cotangents (each cell's swap is independent), so its mean's two-sided p-value over sign patterns is
    exact: every pattern up to MAX_FLIPS seeds, else FLIPS drawn ones (``seed``), p = (1 + hits) / (1 + FLIPS).
    Returns (that mean, p)."""
    z = (_weights(x)[:, None] * np.log(np.asarray(actual) / np.asarray(rotated_moves))).sum(0) / 2
    if not np.isfinite(z).all():
        raise ValueError("a move that is zero or not finite: no premise test")
    if len(z) <= MAX_FLIPS:
        signs = 1 - 2 * ((np.arange(2 ** len(z))[:, None] >> np.arange(len(z))) & 1)
        return float(z.mean()), float((np.abs(signs @ z) >= abs(z.sum()) * (1 - 1e-12)).mean())
    signs = np.random.default_rng(seed).choice((-1, 1), (FLIPS, len(z)))
    return float(z.mean()), float((1 + (np.abs(signs @ z) >= abs(z.sum()) * (1 - 1e-12)).sum()) / (1 + FLIPS))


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
    """The LAW gate's null at one row and level (`row_null`): error / se's ``low`` and ``high`` quantiles at level / 2
    and 1 - level / 2; ``power``, the share of null resamples whose half-width (high - low) / 2 x se is within the power
    target."""
    level: float
    low: float
    high: float
    power: float


def _resampled(x, draws: np.ndarray, count: int, rng):
    """(error, se) of ``count`` resamples (`law_statistic`) picking, per size and seed, one of the cell's ``draws``
    (sizes x seeds x K x (move, law)): the seeds stay the row's own."""
    sizes, seeds, k, _ = draws.shape
    pick = rng.integers(0, k, (count, sizes, seeds))
    chosen = draws[np.arange(sizes)[:, None], np.arange(seeds)[None, :], pick]
    return law_statistic(x, chosen[..., 0], chosen[..., 1])


def row_null(x, draws: np.ndarray, level: float, target: float, alarms: int, batch: int = 2 ** 14) -> LawNull:
    """The row's null at ``level`` from ceil(``alarms`` / level) resamples (`_resampled`) of ``draws``: per cell the
    row's own (move, law) and its `null_draws`. Under the premise they are exchangeable within the cell (each an iid
    Haar rotation of one orbit) and independent across cells, so given the cells' sets the row's own statistic is
    one uniform pick per cell: an exact randomization test at any shape and level (to the resamples' resolution);
    ``target``: the power target."""
    rng, t, se = np.random.default_rng(0), [], []
    total = math.ceil(alarms / level)
    for start in range(0, total, batch):
        error, s = _resampled(x, draws, min(batch, total - start), rng)
        t.append(error / s)
        se.append(s)
    t, se = np.concatenate(t), np.concatenate(se)
    if not np.isfinite(t).all():
        raise ValueError("a null resample's law has no positive seed mean at some size: no null")
    low = float(np.quantile(t, level / 2, method="lower"))
    high = float(np.quantile(t, 1 - level / 2, method="higher"))
    return LawNull(level, low, high, float(((high - low) / 2 * se <= target).mean()))


def rank(x, draws: np.ndarray, t: float, count: int, seed: int = 0) -> float:
    """``t``'s rank (1 + #{resampled t <= t}) / (1 + ``count``) among ``count`` resamples of ``draws`` (`_resampled`):
    uniform when ``t`` is one pick per cell of the pool, as `row_null` assumes."""
    error, se = _resampled(x, draws, count, np.random.default_rng(seed))
    return float((1 + (error / se <= t).sum()) / (1 + count))


@dataclass(frozen=True)
class LawCheck(Check):
    """A LAW row: gated at its own null (`row_null`), exact under the law's premise; a pass rests on that premise
    being unrefuted (`premise_p`), not verified."""
    correction: float = field(kw_only=True)     # the slope the executed step's departure from U adds (`law_check`)
    shapes: tuple = field(kw_only=True)         # (fan-in, outputs) per size
    tokens: int = field(kw_only=True)           # the rows per step
    premise: tuple = field(kw_only=True)        # `premise_p` of U's move against its rotation's (() if not read)
    draws: np.ndarray | None = field(kw_only=True, default=None, compare=False)    # `null_draws` per size and seed
    null: LawNull | None = field(kw_only=True, default=None)

    def _null(self, level: float) -> LawNull:
        if self.null is None or self.null.level != level:
            raise ValueError(f"{self.name}: no law null at level {level}")
        return self.null

    def margin(self, level: float, seeds: int | None = None) -> float:
        """The null's half-width x se (`LawNull`, at this row's cells and seed count)."""
        if seeds not in (None, self.seeds):
            raise ValueError(f"{self.name}: its null is drawn at {self.seeds} seeds, not {seeds}")
        null = self._null(level)
        return (null.high - null.low) / 2 * self.se

    def failure(self, allowance: float, level: float) -> str | None:
        """Why error / se falls outside the null's quantiles (`LawNull`); None if inside. The law is exact under its
        premise, so no ``allowance``."""
        if allowance != 0:
            raise ValueError(f"{self.name}: a LAW row takes no allowance ({allowance})")
        null = self._null(level)
        t = self.error / self.se
        if not math.isfinite(t):
            return f"{self}: NaN slope"
        return None if null.low <= t <= null.high else f"{self}: error / se {t:+.2f} outside [{null.low:+.2f}, " \
                                                         f"{null.high:+.2f}]"

    def seeds_needed(self, allowance: float, level: float) -> int | None:
        """None if the margin is within ``allowance``, else the seeds that bring it within at this spread and null
        (approximate: the null's quantiles narrow with the seeds)."""
        margin = self.margin(level)
        return None if margin <= allowance else math.ceil(self.seeds * (margin / allowance) ** 2)


def law_check(name: str, x, measured, law, off, shapes: tuple = (), tokens: int = 0, premise: tuple = (),
              draws: np.ndarray | None = None) -> LawCheck:
    """U's measured RMS slope over log sizes ``x`` against the law's (`law_statistic`; ``measured``: RMS, ``law``: mean
    squares, sizes x seeds, paired by seed). ``off``: per size and seed, log of the executed update's output RMS over lr
    U's on the same kernels, so U's mean square is the measured one over exp(2 off) (the statistic the law null
    calibrates); `correction`: the slope the executed step's departure adds (signed: a uniform damping adds none). A
    law that is not finite, or whose seeds' mean is not positive at a size, gives no slope: its engine slope is NaN."""
    off = np.broadcast_to(np.asarray(off, dtype=float), np.shape(law))
    M, law = np.asarray(measured, dtype=float) ** 2 * np.exp(-2 * off), np.asarray(law, dtype=float)
    w = _weights(x)
    slope = lambda v: float((w * np.log(v.mean(1))).sum()) / 2   # noqa: E731
    fields = dict(shapes=shapes, tokens=tokens, premise=premise, draws=draws)
    if not (np.isfinite(law).all() and np.isfinite(off).all() and (law.mean(1) > 0).all()):
        return LawCheck("delta", name, math.nan, slope(M), math.nan, M.shape[1], correction=math.nan, **fields)
    _, se = law_statistic(x, M, law)
    return LawCheck("delta", name, slope(law), slope(M), float(se), M.shape[1],
                    correction=slope(law * np.exp(2 * off)) - slope(law), **fields)
