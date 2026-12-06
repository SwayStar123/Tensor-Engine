"""Optimizer updates in the infinite-width limit.

With a fixed batch (B x positions = M examples per step) the gradient of a weight is an outer product,
G = sum_m g_m x_m^T: a finite-rank matrix whose factors are vectors of the program. The optimizers
then act as (Tensor Programs IVb):

* SGD (with momentum): a finite-rank sum of such outer products. Its action on a vector y is
  D K (X^T y): the inner products X^T y are moments (LLN over the input space).
* Muon (Nesterov momentum, then Newton-Schulz orthogonalisation): a polynomial in G G^T applied to G,
  which stays in the span of the same factors: D K' X^T, with K' computed from the Gram matrices
  D^T D and X^T X (moments). Exact for the executed quintic iteration, and for the exact polar factor
  (`polar_core`).
* Adam (or any entrywise map): Delta W_ij = psi(G_1,ij, ..., G_t,ij), a nonlinear function of the
  pair of coordinates (i, j) (TP IVb's OuterNonlin). Its action (Delta W y)_i = n E_j[psi(...) y_j] is
  an integral over the input coordinates j, estimated with a fixed random sample of them (and of the
  output coordinates for Delta W^T).

Updates act at leading order in the width: an entrywise or orthogonalising map is (up to the damping
eps) invariant to the scale of G, so only G's leading order enters (its largest that does not cancel,
`leading_common`); the orders below it are unread, a floor at their response (`response`, `limits.LimitRule.floor`).
"""
from __future__ import annotations

import functools
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import torch

from ..calculus import Transform
from ..errors import LimitRefusal
from ..newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, Orthogonaliser, polar     # Muon's, as executed
from .nulltest import Resolution
from .claim_bridge import sum_power
from .series import (ROUNDING, UNDETERMINED, Families, Floor, Origin, Parity, Scalar, Series, derivation_origin,
                     highest, kept_window, merged, odd_product, par_merge, par_mul, product_floor, product_origin,
                     sum_origin)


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
    """Factors of the largest nonzero gradient order, the products' floor and their decided orders below that one
    ({order: (D, X, D's parity, X's, dependencies, origin)}, `below_floor`), or None for identically zero products.

    A small residue can hide a nonzero asymptotic leading term: descend only after an exact cancellation certificate
    for the stored factors. Cancellation beyond the complete product window, or onto the factors' floors, is refused."""
    orders: dict = {}
    for d, x in pairs:
        for ed, td in d.terms.items():
            for ex, tx in x.terms.items():
                orders.setdefault(ed + ex, []).append((td, tx))
    floor = merged(*(product_floor(d, x) for d, x in pairs))
    if not orders or not any(_meets(td, tx) for products in orders.values() for td, tx in products):
        # every product exactly zero: no gradient (not a cancellation), unless the decided factors' floors make one; an
        # undetermined factor's refusal reaches the weight through its cotangent (`GrownMatrix.step`)
        if floor is not None and not any(d.undetermined or x.undetermined for d, x in pairs):
            raise LimitRefusal(f"the gradient {UNDETERMINED}: every product of its decided orders is zero, its floor "
                               f"r^{floor.order} is not")
        return None
    top = max(orders)
    for best in sorted((e for e in orders if e >= top - kept_window()), reverse=True):
        if floor is not None and best <= floor.order:
            raise LimitRefusal(f"the gradient {UNDETERMINED}: its order r^{best} (its top r^{top}, cancelled above it "
                               f"if lower) is at or below its floor r^{floor.order}")
        norm, scale = _residue(orders[best])
        if norm > ROUNDING * scale:
            break
        if not _exact_cancellation(orders[best]):
            raise LimitRefusal(f"gradient_cancellation_unproved: the gradient at r^{best} is within rounding "
                               "of zero, but exact cancellation is not established")
    else:
        raise LimitRefusal(f"the gradient cancels in every order from r^{top} to r^{top - kept_window()}: "
                           "its leading order is below the kept window")
    ds, xs, pd, px, dd, dx, origins = [], [], None, None, Families(), Families(), []
    for td, tx in orders[best]:
        ds.append(td.coef)
        xs.append(tx.coef)
        pd = td.parity if pd is None else par_merge(pd, td.parity)
        px = tx.parity if px is None else par_merge(px, tx.parity)
        dd |= td.dependencies
        dx |= tx.dependencies
        origins.append(product_origin(td.origin, tx.origin))
    below = {}
    for e, products in orders.items():
        products = [(td, tx) for td, tx in products if _meets(td, tx)]
        if e < best and products and (floor is None or e > floor.order):
            below[e] = (torch.cat([td.coef for td, _ in products], 1), torch.cat([tx.coef for _, tx in products], 1),
                        functools.reduce(par_merge, (td.parity for td, _ in products)),
                        functools.reduce(par_merge, (tx.parity for _, tx in products)),
                        Families().union(*(td.dependencies | tx.dependencies for td, tx in products)),
                        sum_origin(*(product_origin(td.origin, tx.origin) for td, tx in products)))
    # only the products' order matters (uses may scale their two factors differently, e.g. W and W^T):
    # put it all on D
    return torch.cat(ds, 1), torch.cat(xs, 1), best, Fraction(0), pd, px, dd, dx, sum_origin(*origins), floor, below


def below_floor(below: dict) -> Floor | None:
    """The unread part of a step reading `leading_common`'s lead alone: its orders ``below``."""
    if not below:
        return None
    return Floor(max(below), functools.reduce(par_merge, (par_mul(pd, px) for _, _, pd, px, _, _ in below.values())))


def _meets(td, tx) -> bool:
    """Whether two factor terms share a column where both are nonzero (a nonzero product)."""
    return bool((td.coef.any(dim=0) & tx.coef.any(dim=0)).any())


def response(e, scale, exp, degree=0) -> Fraction:
    """Where a part of order ``e`` of its input that a step does not read moves it: a map homogeneous of degree p in the
    input (a normalised step, Adam's or Muon's over its denominator's order ``scale``: p = 0; a linear one: p = 1), at
    r^(exp + p scale) on the orders it reads, moves by r^(exp + e - (1 - p) scale), at most its own order."""
    return exp + e - (1 - degree) * highest(scale, e)


def _exact_cancellation(products: list) -> bool:
    """Certify zero by grouping equal input columns and summing output columns as exact dyadic rationals.

    This is a sufficient certificate; other linear dependencies are refused. Zero columns contribute no product,
    including when the two factors have disjoint column support."""
    groups: dict = {}
    for td, tx in products:
        for d, x in zip(td.coef.T.tolist(), tx.coef.T.tolist()):
            if not any(d) or not any(x):
                continue
            key = tuple(x)
            total = groups.setdefault(key, [Fraction(0)] * len(d))
            for i, value in enumerate(d):
                total[i] += Fraction(value)
    return all(not any(total) for total in groups.values())


def _residue(products: list) -> tuple[float, float]:
    """(|D X^T|_F, sum_k |d_k| |x_k|) of D X^T = sum_k d_k x_k^T over the products' columns: |D X^T|_F = |R_D R_X^T|_F
    (R the QR factors), accurate where the Gram form loses half the digits."""
    d = torch.cat([td.coef for td, _ in products], 1)
    x = torch.cat([tx.coef for _, tx in products], 1)
    r_d, r_x = torch.linalg.qr(d, mode="r")[1], torch.linalg.qr(x, mode="r")[1]
    return float((r_d @ r_x.T).norm()), float((d.norm(dim=0) * x.norm(dim=0)).sum())


PARALLEL = 1e-6        # 1 - cos^2 below which two columns are proportional (the series' rounding is `ROUNDING`)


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
    resolved = resolution.resolved("param", name, raw, (left * left).T @ (right * right), n)
    if squares:
        parallel = raw * raw >= (1 - PARALLEL) * (left * left).sum(0)[:, None] * (right * right).sum(0)[None, :]
        resolved = resolved | parallel
    return raw * resolved * (base / n), (raw * ~resolved * math.sqrt(base / n) if not bool(resolved.all()) else None)


def _along(along: tuple | None, transpose: bool):
    """The restriction of parities to the sources that vary along the summed side (the output's for Delta W^T)."""
    if along is None:
        return lambda parity: parity
    return along[1] if transpose else along[0]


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
    along: tuple | None = None                # the parities that can zero a moment over (input, output) (`Layout.along`)
    grow_in: int = 1                          # growing dims per side: the powers of r a moment over it sums
    grow_out: int = 1

    def apply(self, y: Series, transpose: bool = False) -> Series:
        """Delta W y (y: (c_in, m)), or Delta W^T y (y: (c_out, m))."""
        left, right, k, base, grow = (self.x, self.d, self.k.T, self.base_out, self.grow_out) if transpose else \
            (self.d, self.x, self.k, self.base_in, self.grow_in)
        along = _along(self.along, transpose)
        floor = product_floor(left, right, y, shift=self.exp + sum_power(grow, zero_mean=False))
        out = Series(floor=None if floor is None else Floor(floor.order, par_merge(left.parity, Parity())))
        for er, tr in right.terms.items():
            for ey, ty in y.terms.items():
                if odd_product(along(par_mul(tr.parity, ty.parity)), {}):
                    continue
                inner, fluctuation = moment(tr.coef, ty.coef, base, self.resolution, self.name, squares=True)
                for el, tl in left.terms.items():
                    origin = derivation_origin((el, left, tl), (er, right, tr), (ey, y, ty))
                    out.add_term(el + self.exp + er + ey + sum_power(grow, zero_mean=False),
                                 tl.coef @ (k @ inner), tl.parity,
                                 origin, dependencies=tl.dependencies | tr.dependencies | ty.dependencies)
                    if fluctuation is not None:
                        out.add_term(el + self.exp + er + ey + sum_power(grow, zero_mean=True),
                                     tl.coef @ (k @ fluctuation), {},
                                     Origin.CLT, dependencies=tl.dependencies | tr.dependencies | ty.dependencies)
        return out.prune()

    def entry_rms(self) -> tuple[Fraction, float] | None:
        """(exponent, coefficient) of the RMS entry of Delta W at leading order."""
        if self.d.is_zero or self.x.is_zero:       # an undetermined factor's refusal reaches the weight (`GrownMatrix.step`)
            return None
        d, x = self.d.terms[self.d.lead].coef, self.x.terms[self.x.lead].coef
        a = d.T @ d / d.shape[0]
        b = x.T @ x / x.shape[0]
        ms = torch.trace(self.k.T @ a @ self.k @ b).clamp_min(0).item()
        return self.exp + self.d.lead + self.x.lead, ms ** 0.5


REACH = 1e6        # a width ratio no run reaches: a regime that starts beyond it is not the one a run sees
UNREACHED: list[float] = []     # crossover ratios of retained damping regimes beyond REACH (`take_unreached`)


def representable(coefficient: torch.Tensor, what: str) -> torch.Tensor:
    """``coefficient`` if finite; else refuse (unsupported: `reference.limit_reference` reports it out of reach): a
    damped regime's expansion in powers of sqrt(v) / eps (or |G| / eps) whose coefficients leave the float range starts
    beyond any reachable width, and inf or nan must not enter a move."""
    if not bool(torch.isfinite(coefficient).all()):
        raise LimitRefusal(f"{what}: a coefficient beyond the float range (its crossover is beyond REACH)")
    return coefficient


def crossover(ratio: float, power: float) -> float:
    """ratio ** power (ratio >= 0), the width ratio where two regimes cross: inf beyond the float range (its log)."""
    if ratio == 0:
        return 0.0
    return ratio ** power if power * math.log(ratio) < math.log(sys.float_info.max) - 1 else math.inf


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


def _psd_roots(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A^(1/2) and its pseudo-inverse of a PSD Gram matrix. Eigenvalues at or below n u lambda_max read as 0: the
    Gram's own rounding (its eigenvalues carry errors ~ u lambda_max, i.e. sqrt(u) in singular values), not `polar`'s
    singular-value cut."""
    w, v = torch.linalg.eigh(a)
    keep = w > w.abs().max() * a.shape[0] * torch.finfo(a.dtype).eps
    root = w.clamp_min(0).sqrt() * keep
    inverse = torch.where(keep, root.reciprocal(), 0.0)
    return v * root @ v.T, v * inverse @ v.T


def polar_core(k: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """The exact polar factor of Y = D K X^T in the span of the factors, A = D^T D, B = X^T X: with D = Q_D A^(1/2) and
    X = Q_X B^(1/2) (Q_D, Q_X partial isometries), P(Y) = Q_D P(A^(1/2) K B^(1/2)) Q_X^T = D R X^T,
    R = A^(+1/2) P(A^(1/2) K B^(1/2)) B^(+1/2); ``eps`` is inert."""
    root_a, inverse_a = _psd_roots(a)
    root_b, inverse_b = _psd_roots(b)
    return inverse_a @ polar(root_a @ k @ root_b) @ inverse_b


def muon_core(d: torch.Tensor, x: torch.Tensor, e_d: Fraction, e_x: Fraction, coefs: torch.Tensor,
              base_in: float, base_out: float, grow_in: int, grow_out: int, eps: Scalar | None,
              orthogonaliser: Orthogonaliser = Orthogonaliser.NEWTON_SCHULZ):
    """The Muon direction for G = D diag(coefs) X^T (leading orders) as a list of (total width exponent, core K)
    for D K X^T, from the Gram matrices (moments over growing sides, plain sums over fixed ones). The exact polar
    factor is the limit of the normalised iteration: the same exponent -e_norm, and eps is inert (P(c G) = P(G))."""
    a = d.T @ d * (base_out / d.shape[0] if grow_out else 1.0)
    b = x.T @ x * (base_in / x.shape[0] if grow_in else 1.0)
    # ||G||_F is the square root of the sum of its squared entries.
    e_norm = e_d + e_x + sum_power(grow_in + grow_out, zero_mean=False) / 2
    core = torch.diag(coefs)
    if eps is not None and eps.exp > e_norm and eps.coef > 0 and not orthogonaliser.rules.eps_inert:
        norm = torch.trace(core.T @ a @ core @ b).clamp_min(0).sqrt().item()       # the gradient norm's coefficient
        reach = crossover(norm / eps.coef, 1 / float(eps.exp - e_norm))
        if reach > REACH:
            UNREACHED.append(reach)
        return _damped_muon_core(core, a, b, norm, e_norm, eps)
    eps_c = eps.coef if eps is not None and eps.exp == e_norm else 0.0
    return [(-e_norm, orthogonaliser.rules.span_core(core, a, b, eps_c))]


def _damped_muon_core(core: torch.Tensor, a: torch.Tensor, b: torch.Tensor, norm: float, e_norm: Fraction,
                      eps: Scalar) -> list[tuple[Fraction, torch.Tensor]]:
    """Newton--Schulz as a retained series when epsilon has the larger width exponent."""
    gap = eps.exp - e_norm
    ratio_exp = -gap
    terms = {}
    j = 0
    while j == 0 or j * gap <= kept_window():
        terms[-eps.exp + j * ratio_exp] = representable(core / eps.coef * (-norm / eps.coef) ** j,
                                                        f"Muon's damped core at r^{-eps.exp + j * ratio_exp}")
        j += 1

    def add(*polys):
        out = {}
        for poly, scale in polys:
            for exponent, coefficient in poly.items():
                out[exponent] = out.get(exponent, 0) + scale * coefficient
        lead = max(out)
        return {e: c for e, c in out.items() if lead - e <= kept_window()}

    def odd_power(poly, degree):
        """The degree-fold alternating product K B K^T A K ...: each of its degree - 1 Gram factors is r^e_norm."""
        paths = {Fraction(0): None}
        for index in range(degree):
            grown = {}
            for total, product in paths.items():
                for exponent, coefficient in poly.items():
                    if product is None:
                        value = coefficient
                    elif index % 2:
                        value = product @ b @ coefficient.T
                    else:
                        value = product @ a @ coefficient
                    e = total + exponent
                    grown[e] = grown.get(e, 0) + value
            lead = max(grown)
            paths = {e: c for e, c in grown.items() if lead - e <= kept_window()}
        return {e + (degree - 1) * e_norm: c for e, c in paths.items()}

    ca, cb, cc = NEWTON_SCHULZ
    for _ in range(NEWTON_SCHULZ_STEPS):
        third = odd_power(terms, 3)
        fifth = odd_power(terms, 5)
        terms = add((terms, ca), (third, cb), (fifth, cc))
    return sorted(terms.items(), reverse=True)


# ----- entrywise updates (Adam) --------------------------------------------------------------------

def take_unreached() -> list[float]:
    """Impractical crossover ratios since the last call (norm-eps terms are retained as exact radial terms)."""
    out = list(UNREACHED)
    UNREACHED.clear()
    return out


def adam_direction(gs: list[torch.Tensor | None], exps: list, betas, eps: Scalar | None,
                   window: Fraction | None = None) -> list:
    """Adam's normalised steps psi_1..psi_T (bias-corrected m / (sqrt(v) + eps)) from gradient arrays at
    exponents ``exps`` (None: exactly zero), each as {order shift: array} (`AdamRunning`, which keeps the same state
    incrementally)."""
    adam = AdamRunning(betas, eps, window)
    return [adam.push({} if e is None else {e: g}) for g, e in zip(gs, exps)]


class AdamRunning:
    """Adam's normalised step on a stream of gradients, each its arrays by exponent: psi_t = bias-corrected
    m F(sqrt(v)), F(u) = 1 / (u + eps), as {order shift: array} (psi = sum r^shift array); the EMAs are the state, so a
    step costs O(entries) whatever the number of steps before it. Entrywise: each entry has its own leading exponent L,
    the largest nonzero there so far (the larger ones' EMAs vanish there), and steps O(1) whatever L, m_L F(sqrt(v_L)).
    An eps of exponent L adds to u; a larger one dominates it, and F is the SGD-like series 1 / eps - u / eps^2 + ... in
    powers of sqrt(v) / eps, kept down to ``window`` below its first order (the asymptotic regime even where a small
    damping coefficient puts the crossover at a very large width; one beyond REACH is recorded, `take_unreached`). The
    lower exponents o (and a smaller eps) enter at first order, m_o F + m_L F' w_Lo / sqrt(v_L), w_Lo the EMA of
    g_L g_o. ``reads`` lists, per L leading some entry, (what its entries' steps miss: the gradients' unknown part, the
    second order 2 o - L of the largest such o, F's truncation; F's argument's order; L's parity)
    (`limits.LimitRule.floor`); ``sources`` per order shift its terms' exponents, the one supplying the shift first
    (None: eps)."""

    def __init__(self, betas, eps: Scalar | None, window: Fraction | None = None):
        self.betas, self.eps, self.window = betas, eps, kept_window() if window is None else window
        self.t = 0
        self.m: dict = {}           # per exponent: the EMA of its arrays
        self.v: dict = {}           # per exponent: the EMA of their squares
        self.w: dict = {}           # per pair of exponents (larger first): the EMA of their arrays' products
        self.parity: dict = {}      # per exponent: its arrays' parity
        self.unknown: Floor | None = None
        self.reads: list = []
        self.sources: dict = {}

    def push(self, gs: dict, unknown: Floor | None = None, parities: dict | None = None) -> dict | None:
        """``gs``: this step's gradient arrays by exponent; ``unknown``: its unread part; ``parities``: the arrays'."""
        b1, b2 = self.betas
        self.t += 1
        for e in self.m:
            self.m[e].mul_(b1)      # in place: the EMAs are this object's own
            self.v[e].mul_(b2)
        for w in self.w.values():
            w.mul_(b2)
        for e, g in gs.items():
            parity = Parity.of((parities or {}).get(e, {}))
            if e in self.m:
                self.parity[e] = par_merge(self.parity[e], parity)
            else:
                self.w.update({(max(e, o), min(e, o)): torch.zeros_like(g) for o in self.m})
                self.m[e], self.v[e], self.parity[e] = torch.zeros_like(g), torch.zeros_like(g), parity
            self.m[e].add_((1 - b1) * g)
            self.v[e].add_((1 - b2) * g * g)
        for (a, b), w in self.w.items():
            if a in gs and b in gs:
                w.add_((1 - b2) * gs[a] * gs[b])
        self.unknown = merged(self.unknown, unknown)
        if not self.m:
            return None
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        eps = self.eps
        orders = sorted(self.m, reverse=True)
        free = torch.ones_like(self.v[orders[0]], dtype=torch.bool)       # the entries no exponent leads yet
        step, size, self.reads, self.sources = {}, {}, [], {}
        for i, e in enumerate(orders):
            here = free & (self.v[e] > 0)
            if not bool(here.any()):
                continue
            free &= ~here
            root = torch.where(here, self.v[e] / c2, 0.0).sqrt()
            f, df, truncated = self._denominator(root, here, e)
            lead = torch.where(here, self.m[e] / c1, 0.0)
            terms = [(e + k, lead * a, (e,)) for k, a in f.items()]
            lower = [o for o in orders[i + 1:] if bool((here & (self.v[o] > 0)).any())]
            for o in lower:
                cross = lead * torch.where(here, self.w[e, o] / c2 / torch.where(here, root, 1.0), 0.0)
                terms += [(o + k, torch.where(here, self.m[o] / c1, 0.0) * a, (o, e)) for k, a in f.items()]
                terms += [(e + o + k, cross * a, (o, e)) for k, a in df.items()]
            small = eps is not None and eps.exp < e         # an eps below L: a first-order term too
            if small:
                terms += [(e + eps.exp + k, lead * eps.coef * a, (None, e)) for k, a in df.items()]
            for shift, array, source in terms:
                array = representable(array, f"Adam's step at r^{shift}")
                step[shift] = step[shift] + array if shift in step else array
                size[shift] = size[shift] + array.abs() if shift in size else array.abs()
                self.sources.setdefault(shift, set()).add(source)
            missed = [self.unknown, None if truncated is None else Floor(truncated, self.parity[e])]
            second = highest(*lower[:1], eps.exp if small else None)
            if second is not None:
                missed.append(Floor(2 * second - e, functools.reduce(par_merge, (self.parity[o] for o in [e, *lower]))))
            self.reads.append((merged(*missed), highest(e, None if eps is None else eps.exp), self.parity[e]))
        # an entry no exponent leads takes the others' floors, its unknown part read at their scales (an open gap: a
        # floor's support rarely says where it vanishes); with none, the unknown part is the whole step
        if not self.reads and self.unknown is not None:
            self.reads.append((self.unknown, None if eps is None else eps.exp, None))
        # a sum within rounding of its parts is an exact cancellation (a first step's first order, sign-like, is zero)
        return {shift: torch.where(array.abs() > ROUNDING * size[shift], array, 0.0)
                for shift, array in step.items()} or None

    def origin(self, shift, origins: dict) -> Origin:
        """Order ``shift``'s origin from its exponents' ``origins``: its terms' supplying ones (`derivation_origin`)."""
        return sum_origin(*(Origin.ALGEBRAIC if source[0] is None else origins[source[0]]
                            for source in self.sources[shift]))

    def _denominator(self, root: torch.Tensor, here: torch.Tensor, e) -> tuple[dict, dict, Fraction | None]:
        """F and F' at u = root r^e on the entries ``here`` (``root`` is zero elsewhere), each as {order: array}, and
        the input order whose response is F's truncation (None: exact)."""
        eps = self.eps
        if eps is not None and eps.exp > e:
            gap, x = e - eps.exp, root / eps.coef
            reach = crossover(float(x.max()), 1 / float(-gap)) if x.numel() else 0.0      # sqrt(v) = eps
            if reach > REACH:
                UNREACHED.append(reach)
            terms = 1
            while terms * -gap <= self.window:
                terms += 1
            f = {-eps.exp + j * gap: (-1) ** j * x ** j / eps.coef for j in range(terms)}
            df = {-2 * eps.exp + (j - 1) * gap: (-1) ** j * j * x ** (j - 1) / eps.coef ** 2 for j in range(1, terms)}
            return f, df, eps.exp + (terms + 1) * gap
        den = torch.where(here, root, 1.0) + (eps.coef if eps is not None and eps.exp == e else 0.0)
        return {-e: torch.where(here, 1 / den, 0.0)}, {-2 * e: torch.where(here, -1 / den ** 2, 0.0)}, None


def _add_into(total: dict, step: dict | None, scale: float) -> None:
    for shift, psi in (step or {}).items():
        total[shift] = total[shift] + scale * psi if shift in total else scale * psi


@dataclass
class AdamPairs:
    """Adam on a weight whose two sides grow: Delta W_ij from the gradient history at coordinates (i, j),
    integrated over a fixed sample of input coordinates (and of output ones for Delta W^T). Delta W is kept on the two
    blocks the products read, all rows x the sampled columns and the sampled rows x all columns, each with its Adam state
    (`AdamRunning`) and the sum of its steps."""
    c_in: int
    c_out: int
    base_in: float
    base_out: float
    hyper: Hyper
    sample: int
    gen: torch.Generator
    resolution: Resolution | None = None         # the run's null tests of the products' sums (`moment`); None: untested
    name: str = ""
    along: tuple | None = None                   # the parities that can zero a moment over (input, output) (`Layout.along`)
    grow_in: int = 1                             # growing dims per side: the powers of r a product's sum over it has
    grow_out: int = 1
    rows: torch.Tensor | None = None
    cols: torch.Tensor | None = None
    par_d: dict | None = None
    par_x: dict | None = None
    dependencies: Families = Families()
    floor: Callable = field(kw_only=True)        # its rule's `limits.LimitRule.floor`

    def __post_init__(self):
        self.cols = torch.randperm(self.c_in, generator=self.gen)[:min(self.sample, self.c_in)]
        self.rows = torch.randperm(self.c_out, generator=self.gen)[:min(self.sample, self.c_out)]
        eps = self._stored_eps()
        self.on_cols = AdamRunning(self.hyper.betas, eps)       # Delta W[:, cols]
        self.on_rows = AdamRunning(self.hyper.betas, eps)       # Delta W[rows, :]
        self.total_cols: dict = {}
        self.total_rows: dict = {}
        self.last_rows: dict | None = None
        self.origins: dict = {}                  # per order shift of the steps
        self.gradient_origins: dict = {}         # per gradient order
        self.live = False

    def add_step(self, factors) -> None:
        scale = -self.hyper.lr.coef * self.hyper.mult.coef
        cols, rows, floor, parities = {}, {}, None, {}
        if factors is not None:
            d, x, e_d, e_x, pd, px, dd, dx, origin, floor, below = factors
            e = e_d + e_x
            for o, (d_o, x_o, pd_o, px_o, dependencies, gradient) in ({e: (d, x, pd, px, dd | dx, origin)}
                                                                       | below).items():
                cols[o], rows[o], parities[o] = d_o @ x_o[self.cols].T, d_o[self.rows] @ x_o.T, par_mul(pd_o, px_o)
                self.par_d = pd_o if self.par_d is None else par_merge(self.par_d, pd_o)
                self.par_x = px_o if self.par_x is None else par_merge(self.par_x, px_o)
                self.dependencies |= dependencies
                known = self.gradient_origins.get(o)
                self.gradient_origins[o] = gradient if known is None else sum_origin(known, gradient)
            self.live = True
        _add_into(self.total_cols, self.on_cols.push(cols, floor, parities), scale)
        self.last_rows = self.on_rows.push(rows, floor, parities)
        _add_into(self.total_rows, self.last_rows, scale)
        for shift in self.last_rows or {}:
            current = self.on_rows.origin(shift, self.gradient_origins)
            self.origins[shift] = sum_origin(self.origins[shift], current) if shift in self.origins else current

    @property
    def exp(self) -> Fraction:
        """Exponent of Delta W's entries (Adam's step is O(1) per unit lr)."""
        return self.hyper.lr.exp + self.hyper.mult.exp

    def _stored_eps(self) -> Scalar | None:
        # Adam sees the stored gradient mult * G: compare eps with it in effective units
        eps = self.hyper.eps
        if eps is None:
            return None
        return Scalar(eps.coef / self.hyper.mult.coef, eps.exp - self.hyper.mult.exp)

    def apply(self, y: Series, transpose: bool = False) -> Series:
        if not self.live:       # no step read yet (an undetermined gradient's refusal reaches the weight: `GrownMatrix.step`)
            return Series()
        grow, totals = (self.grow_out, self.total_rows) if transpose else (self.grow_in, self.total_cols)
        par = self.par_x if transpose else self.par_d
        step = self.floor(self.exp, *self.on_cols.reads, *self.on_rows.reads)
        orders = ([y.floor.order + self.exp + max(totals)] if y.floor is not None and totals else []) + (
            [step.order + y.top] if step is not None and y.top is not None else [])
        out = Series(floor=Floor(max(orders) + sum_power(grow, zero_mean=False), par_merge(par, Parity()))
                     if orders else None)
        for ey, ty in y.terms.items():
            along = _along(self.along, transpose)
            if odd_product(along(par_mul(self.par_d if transpose else self.par_x, ty.parity)), {}):
                continue
            # the products are sums over the sampled coordinates of the incremental totals (one family per order shift):
            # (Delta W^T y)_j = n_out E_i[Delta W_ij y_i], (Delta W y)_i = n_in E_j[Delta W_ij y_j]
            if transpose:
                sums = {s: moment(blk, ty.coef[self.rows], self.base_out, self.resolution, self.name)
                        for s, blk in self.total_rows.items()}
            else:
                sums = {s: moment(blk.T, ty.coef[self.cols], self.base_in, self.resolution, self.name)
                        for s, blk in self.total_cols.items()}
            for shift, (mean, fluctuation) in sums.items():
                out.add_term(self.exp + shift + ey + sum_power(grow, zero_mean=False), mean, par,
                             product_origin(self.origins[shift], ty.origin),
                             dependencies=self.dependencies | ty.dependencies)
                if fluctuation is not None:
                    out.add_term(self.exp + shift + ey + sum_power(grow, zero_mean=True), fluctuation, {},
                                 Origin.CLT, dependencies=self.dependencies | ty.dependencies)
        return out.prune()

    def _corner(self, blocks: dict) -> dict:
        """The blocks on the first 256 sampled rows and columns (the RMS estimates)."""
        return {s: b[:256][:, self.cols[:256]] for s, b in blocks.items()}

    def entry_rms(self) -> tuple[Fraction, float] | None:
        """(exponent, RMS) of Delta W's entries at the leading order."""
        if not self.live or not self.total_rows:
            return None
        blocks = self._corner(self.total_rows)
        shift = max(blocks)
        return self.exp + shift, blocks[shift].pow(2).mean().sqrt().item()

    def step_rms(self) -> tuple[Fraction, float] | None:
        """(exponent, RMS) of the last update's entries at the leading order."""
        if not self.last_rows:
            return None
        psi = self._corner(self.last_rows)
        shift = max(psi)
        return self.exp + shift, abs(self.hyper.lr.coef * self.hyper.mult.coef) * psi[shift].pow(2).mean().sqrt().item()
