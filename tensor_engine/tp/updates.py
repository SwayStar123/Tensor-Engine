"""Optimizer updates in the infinite-width limit.

With a fixed batch (B x positions = M examples per step) the gradient of a weight is an outer product,
G = sum_m g_m x_m^T: a finite-rank matrix whose factors are vectors of the program. The optimizers
then act as (Tensor Programs IVb):

* SGD (with momentum): a finite-rank sum of such outer products. Its action on a vector y is
  D K (X^T y): the inner products X^T y are moments (LLN over the input space).
* Muon (Nesterov momentum, then Newton-Schulz orthogonalisation): a polynomial in G G^T applied to G,
  which stays in the span of the same factors: D K' X^T, with K' computed from the Gram matrices
  D^T D and X^T X (moments). Exact for the executed quintic iteration, not only for exact U V^T.
* Adam (or any entrywise map): Delta W_ij = psi(G_1,ij, ..., G_t,ij), a nonlinear function of the
  pair of coordinates (i, j) (TP IVb's OuterNonlin). Its action (Delta W y)_i = n E_j[psi(...) y_j] is
  an integral over the input coordinates j, estimated with a fixed random sample of them (and of the
  output coordinates for Delta W^T).

Updates act at leading order in the width: an entrywise or orthogonalising map is (up to the damping
eps) invariant to the scale of G, so only G's leading order enters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import torch

import math

from ..calculus import Transform
from ..newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS     # Muon's quintic, as executed
from .nulltest import Resolution
from .series import Scalar, Series, WINDOW, odd_product, par_merge


@dataclass
class Hyper:
    """How one parameter is updated: its transform (None: frozen, never updated, no lr), its scaled
    hyperparameters, and the multiplier between stored and effective weights."""
    transform: Transform | None
    lr: Scalar | None
    eps: Scalar | None
    mult: Scalar
    betas: tuple = (0.9, 0.99)       # momentum and other execution settings are the transform's own


def leading_common(pairs: list[tuple[Series, Series]]):
    """The outer-product factors (D, X) whose product has the largest exponent, as leading-order arrays.
    Returns (D (c_out, k), X (c_in, k), e_D, e_X, parity_D, parity_X) or None if every product is zero."""
    best = None
    for d, x in pairs:
        if d.is_zero or x.is_zero:
            continue
        e = d.lead + x.lead
        best = e if best is None else max(best, e)
    if best is None:
        return None
    ds, xs, pd, px = [], [], None, None
    for d, x in pairs:
        if d.is_zero or x.is_zero or d.lead + x.lead != best:
            continue
        td, tx = d.terms[d.lead], x.terms[x.lead]
        ds.append(td.coef)
        xs.append(tx.coef)
        pd = td.parity if pd is None else par_merge(pd, td.parity)
        px = tx.parity if px is None else par_merge(px, tx.parity)
    # only the products' order matters (uses may scale their two factors differently, e.g. W and W^T):
    # put it all on D
    return torch.cat(ds, 1), torch.cat(xs, 1), best, Fraction(0), pd, px


PARALLEL = 1e-6        # 1 - cos^2 below which two columns are proportional (the series' rounding is ~1e-10)


def moment(left: torch.Tensor, right: torch.Tensor, base: float, resolution: Resolution | None, name: str,
           squares: bool = False):
    """base * mean over the rows of the products ``left`` (n, a)^T ``right`` (n, b), a sum over the particles of a growing
    side (one power of r), split by the null test (`nulltest`): the entries told from zero are the law of large numbers
    (scaled by base / n), the others a zero-mean sum read as its CLT fluctuation (sqrt(base / n) x the particles' sum,
    half a power of r less, a random variable of the limit). ``squares``: a column of ``left`` proportional to a column of
    ``right`` (Cauchy-Schwarz with equality: an input against itself, or against itself a step later) is a sum of terms of one
    sign, nonzero whatever the sample says: never null. Returns (law of large numbers, fluctuation or None)."""
    n = left.shape[0]
    raw = left.T @ right
    if resolution is None:
        return raw * (base / n), None
    resolved = resolution.resolved(name, raw, (left * left).T @ (right * right), n)
    if squares:
        parallel = raw * raw >= (1 - PARALLEL) * (left * left).sum(0)[:, None] * (right * right).sum(0)[None, :]
        resolved = resolved | parallel
    return raw * resolved * (base / n), (raw * ~resolved * math.sqrt(base / n) if not bool(resolved.all()) else None)


# ----- finite-rank updates (SGD, Muon) -------------------------------------------------------------

@dataclass
class FiniteRank:
    """r^exp * D K X^T: D (c_out, k), X (c_in, k) series of columns, K a fixed (k, k) matrix."""
    d: Series
    x: Series
    k: torch.Tensor
    exp: Fraction
    base_in: float
    base_out: float
    resolution: Resolution | None = None      # the run's null tests (`moment`)
    name: str = ""

    def apply(self, y: Series, transpose: bool = False) -> Series:
        """Delta W y (y: (c_in, m)), or Delta W^T y (y: (c_out, m))."""
        left, right, k, base = (self.x, self.d, self.k.T, self.base_out) if transpose else \
            (self.d, self.x, self.k, self.base_in)
        out = Series()
        for er, tr in right.terms.items():
            for ey, ty in y.terms.items():
                if odd_product(tr.parity, ty.parity):
                    continue
                inner, fluctuation = moment(tr.coef, ty.coef, base, self.resolution, self.name, squares=True)
                for el, tl in left.terms.items():
                    out.add_term(el + self.exp + er + ey + 1, tl.coef @ (k @ inner), tl.parity)
                    if fluctuation is not None:
                        out.add_term(el + self.exp + er + ey + Fraction(1, 2), tl.coef @ (k @ fluctuation), {})
        return out.prune()

    def entry_rms(self) -> tuple[Fraction, float] | None:
        """(exponent, coefficient) of the RMS entry of Delta W at leading order."""
        if self.d.is_zero or self.x.is_zero:
            return None
        d, x = self.d.terms[self.d.lead].coef, self.x.terms[self.x.lead].coef
        a = d.T @ d / d.shape[0]
        b = x.T @ x / x.shape[0]
        ms = torch.trace(self.k.T @ a @ self.k @ b).clamp_min(0).item()
        return self.exp + self.d.lead + self.x.lead, ms ** 0.5


REACH = 1e6        # a width ratio no run reaches: a regime that starts beyond it is not the one a run sees
UNREACHED: list[float] = []     # crossover ratios of damping regimes beyond REACH, neglected (`take_unreached`)


def newton_schulz_core(k: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Muon's Newton-Schulz iteration on Y = D K X^T, in the span of the factors: A = D^T D, B = X^T X
    (true sums). Y Y^T Y = D (K B K^T A K) X^T, so the iteration acts on the core K only."""
    ca, cb, cc = NEWTON_SCHULZ
    norm = torch.trace(k.T @ a @ k @ b).clamp_min(0).sqrt()
    k = k / (norm + eps)
    for _ in range(NEWTON_SCHULZ_STEPS):
        s = k @ b @ k.T @ a
        k = ca * k + (cb * s + cc * s @ s) @ k
    return k


def muon_core(d: torch.Tensor, x: torch.Tensor, e_d: Fraction, e_x: Fraction, coefs: torch.Tensor,
              base_in: float, base_out: float, grow_in: int, grow_out: int, eps: Scalar | None):
    """The Muon direction for G = D diag(coefs) X^T (leading orders): core K and exponent of D K X^T's
    core, from the Gram matrices (moments over growing sides, plain sums over fixed ones)."""
    a = d.T @ d * (base_out / d.shape[0] if grow_out else 1.0)
    b = x.T @ x * (base_in / x.shape[0] if grow_in else 1.0)
    e_norm = e_d + e_x + Fraction(grow_in + grow_out, 2)          # ||G||_F's exponent
    eps_c = 0.0
    if eps is not None and eps.exp > e_norm and eps.coef > 0:
        core = torch.diag(coefs)
        norm = torch.trace(core.T @ a @ core @ b).clamp_min(0).sqrt().item()       # the gradient norm's coefficient
        crossover = (norm / eps.coef) ** (1 / float(eps.exp - e_norm)) if norm > 0 else 0.0
        if crossover > REACH:      # the damping wins only beyond any reachable width (`adam_direction`): undamped
            UNREACHED.append(crossover)
            eps = None
    if eps is not None and eps.exp >= e_norm:
        if eps.exp > e_norm:
            raise NotImplementedError("Muon damping dominates the gradient norm")
        eps_c = eps.coef
    k = newton_schulz_core(torch.diag(coefs), a, b, eps_c)
    return k, -e_norm


# ----- entrywise updates (Adam) --------------------------------------------------------------------

def take_unreached() -> list[float]:
    """The crossover ratios `adam_direction` neglected since the last call (the damping dominates the gradient only
    beyond them), cleared."""
    out = list(UNREACHED)
    UNREACHED.clear()
    return out


def adam_direction(gs: list[torch.Tensor | None], exps: list, betas, eps: Scalar | None,
                   window: Fraction = WINDOW) -> list:
    """Adam's normalised steps psi_1..psi_T (bias-corrected m / (sqrt(v) + eps)) from gradient arrays at
    exponents ``exps`` (None: exactly zero), each as {order shift: array}: the step is psi = sum r^shift array. At each
    step only the gradients of the largest exponent so far count. eps of that exponent adds to the denominator (shift 0:
    the step is O(1)); a larger eps dominates it and the step is SGD-like with the damping as its learning rate,
    psi = m / eps - m sqrt(v) / eps^2 + ... in powers of sqrt(v) / eps, whose orders (the gradient's exponent minus eps's,
    per power) are kept down to ``window`` below the first. That regime is the limit r -> infinity of exponents alone: when
    the damping's coefficient is so small that it exceeds the gradient only beyond a width ratio no run reaches (``REACH``,
    crossover (|g| / eps)^(1 / gap), recorded in ``UNREACHED``), the step a run sees is the undamped one and that is what is
    returned (the series of m / eps would otherwise carry coefficients of 1e9 that no Adam step can take)."""
    b1, b2 = betas
    out = []
    for t in range(1, len(gs) + 1):
        live = [e for e in exps[:t] if e is not None]
        if not live:
            out.append(None)
            continue
        top = max(live)
        m = v = None
        for s in range(t):
            g = gs[s] if exps[s] == top else None
            m = (m * b1 if m is not None else 0) + ((1 - b1) * g if g is not None else 0)
            v = (v * b2 if v is not None else 0) + ((1 - b2) * g * g if g is not None else 0)
        m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)
        if eps is not None and eps.exp > top and eps.coef > 0:
            size = max(float(g.abs().pow(2).mean().sqrt()) for g, e in zip(gs[:t], exps[:t]) if g is not None and e == top)
            crossover = (size / eps.coef) ** (1 / float(eps.exp - top)) if size > 0 else 0.0
            if crossover > REACH:
                UNREACHED.append(crossover)
                eps = None
        if eps is not None and eps.exp > top:
            gap = top - eps.exp
            step, root, j = {}, v_hat.sqrt(), 0
            while j == 0 or j * -gap <= window:
                step[(j + 1) * gap] = (-1) ** j * m_hat * root ** j / eps.coef ** (j + 1)
                j += 1
            out.append(step)
            continue
        eps_c = eps.coef if eps is not None and eps.exp == top else 0.0
        den = v_hat.sqrt() + eps_c
        out.append({Fraction(0): torch.where(den > 0, m_hat / torch.where(den > 0, den, torch.ones_like(den)),
                                             torch.zeros_like(den))})
    return out


def accumulate(steps: list, scale: float) -> dict:
    """The sum over steps of ``scale`` times each step's {shift: array} (`adam_direction`)."""
    total: dict = {}
    for step in steps:
        for shift, psi in (step or {}).items():
            total[shift] = total[shift] + scale * psi if shift in total else scale * psi
    return total


@dataclass
class AdamPairs:
    """Adam on a weight whose two sides grow: Delta W_ij from the gradient history at coordinates (i, j),
    integrated over a fixed sample of input coordinates (and of output ones for Delta W^T)."""
    c_in: int
    c_out: int
    base_in: float
    base_out: float
    hyper: Hyper
    sample: int
    gen: torch.Generator
    chunk: int = 1024
    resolution: Resolution | None = None         # the run's null tests (`moment`)
    name: str = ""
    hist: list = field(default_factory=list)     # per step: (D, X, e_G) or None
    rows: torch.Tensor | None = None
    cols: torch.Tensor | None = None
    par_d: dict | None = None
    par_x: dict | None = None

    def __post_init__(self):
        self.cols = torch.randperm(self.c_in, generator=self.gen)[:min(self.sample, self.c_in)]
        self.rows = torch.randperm(self.c_out, generator=self.gen)[:min(self.sample, self.c_out)]

    def add_step(self, factors) -> None:
        if factors is None:
            self.hist.append(None)
            return
        d, x, e_d, e_x, pd, px = factors
        self.hist.append((d, x, e_d + e_x))
        self.par_d = pd if self.par_d is None else par_merge(self.par_d, pd)
        self.par_x = px if self.par_x is None else par_merge(self.par_x, px)

    @property
    def exp(self) -> Fraction:
        """Exponent of Delta W's entries (Adam's step is O(1) per unit lr)."""
        return self.hyper.lr.exp + self.hyper.mult.exp

    def _block(self, rows: torch.Tensor, cols: torch.Tensor) -> dict:
        """Delta W restricted to (rows, cols), in units of r^exp, per order shift (`adam_direction`)."""
        gs, exps = [], []
        for h in self.hist:
            if h is None:
                gs.append(None)
                exps.append(None)
            else:
                d, x, e = h
                gs.append(d[rows] @ x[cols].T)
                exps.append(e)
        steps = adam_direction(gs, exps, self.hyper.betas, self._stored_eps())
        return accumulate(steps, -self.hyper.lr.coef * self.hyper.mult.coef)

    def _stored_eps(self) -> Scalar | None:
        # Adam sees the stored gradient mult * G: compare eps with it in effective units
        eps = self.hyper.eps
        if eps is None:
            return None
        return Scalar(eps.coef / self.hyper.mult.coef, eps.exp - self.hyper.mult.exp)

    def hist_dtype(self):
        for h in self.hist:
            if h is not None:
                return h[0].dtype
        return torch.float64

    def apply(self, y: Series, transpose: bool = False) -> Series:
        out = Series()
        if not any(h is not None for h in self.hist):
            return out
        for ey, ty in y.terms.items():
            if odd_product(self.par_d if transpose else self.par_x, ty.parity):
                continue
            parts: dict = {}
            fluctuations: dict = {}
            if transpose:                      # (Delta W^T y)_j = n_out E_i[Delta W_ij y_i]
                for start in range(0, self.c_in, self.chunk):
                    cols = torch.arange(start, min(start + self.chunk, self.c_in))
                    for shift, blk in self._block(self.rows, cols).items():
                        mean, fluct = moment(blk, ty.coef[self.rows], self.base_out, self.resolution, self.name)
                        parts.setdefault(shift, []).append(mean)
                        fluctuations.setdefault(shift, []).append(fluct if fluct is not None else torch.zeros_like(mean))
                par = self.par_x
            else:                              # (Delta W y)_i = n_in E_j[Delta W_ij y_j]
                for start in range(0, self.c_out, self.chunk):
                    rows = torch.arange(start, min(start + self.chunk, self.c_out))
                    for shift, blk in self._block(rows, self.cols).items():
                        mean, fluct = moment(blk.T, ty.coef[self.cols], self.base_in, self.resolution, self.name)
                        parts.setdefault(shift, []).append(mean)
                        fluctuations.setdefault(shift, []).append(fluct if fluct is not None else torch.zeros_like(mean))
                par = self.par_d
            for shift, chunks in parts.items():
                out.add_term(self.exp + shift + ey + 1, torch.cat(chunks, 0), par)
                if any(bool(f.any()) for f in fluctuations[shift]):
                    out.add_term(self.exp + shift + ey + Fraction(1, 2), torch.cat(fluctuations[shift], 0), {})
        return out.prune()

    def entry_rms(self) -> tuple[Fraction, float] | None:
        """(exponent, RMS) of Delta W's entries at the leading order."""
        if not any(h is not None for h in self.hist):
            return None
        blocks = self._block(self.rows[:256], self.cols[:256])
        if not blocks:
            return None
        shift = max(blocks)
        return self.exp + shift, blocks[shift].pow(2).mean().sqrt().item()
