"""Laws of tensors at init in the Tensor Programs width limit, and the per-primitive recursion on them
(`docs/research/cross_arch_conversion.md` §2, *Exact a_h*): no particles.

Rows are any fixed index set ((batch, position) pairs times a tensor's fixed axes). A tensor on a growing axis is a
`Law` over that axis's i.i.d. coordinates: terms c(row) prod_k f_k(G_k(row)), each G_k a linear combination of jointly
Gaussian leaves (`Family`: one per matrix and direction, over the rows of all its uses), at one leading exponent in r
whose coefficient alone is kept. A fixed tensor is a deterministic array. A `Recursion` runs each op's primitive
`kernel` (input laws to its output's) forward and `kernel_backward` (its output gradient's law to its inputs') backward.
Every expectation over a Gaussian block goes through the injected backend (`Quadrature`, the default: Isserlis and the
trapezoid rule of `expectation`, each with an error bound). Every array carries its numerical error (`Num`): each
integral's own, and its inputs' propagated to first order (Price's theorem; `KERNEL_FIRST_ORDER_ERROR`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property
from fractions import Fraction
from typing import Callable

import numpy as np
import torch

from .. import torch_ops
from ..activations import ACTIVATIONS
from ..errors import KernelRefused
from ..graph import Dim
from ..primitives import of
from . import expectation
from .program import LimitModel

TOL = 1e-10         # each trapezoid integral's error tolerance (relative to its envelope's mean)
CHUNK = 64          # covariances per trapezoid call (its grid's memory)


# ----- arrays with error bounds ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Num:
    """An array ``v`` and an entrywise bound ``e`` on its numerical error (products: first order and cross term)."""
    v: np.ndarray
    e: np.ndarray

    @staticmethod
    def of(v, e=0.0) -> Num:
        v = np.asarray(v, dtype=float)
        return Num(v, np.broadcast_to(np.asarray(e, dtype=float), v.shape).copy())

    def __add__(self, o) -> Num:
        o = _num(o)
        return Num(self.v + o.v, self.e + o.e)

    def __neg__(self) -> Num:
        return Num(-self.v, self.e)

    def __mul__(self, o) -> Num:
        o = _num(o)
        return Num(self.v * o.v, np.abs(self.v) * o.e + self.e * np.abs(o.v) + self.e * o.e)

    def __matmul__(self, o) -> Num:
        return Num(self.v @ o.v, np.abs(self.v) @ o.e + self.e @ np.abs(o.v) + self.e @ o.e)

    def map(self, f: Callable) -> Num:
        """A structural map (reshape, index, transpose, sum), applied to the error alike."""
        return Num(f(self.v), f(self.e))

    def power(self, p: float) -> Num:
        """v^p, its error to first order (v > 0)."""
        return Num(self.v ** p, np.abs(p * self.v ** (p - 1)) * self.e)

    @property
    def T(self) -> Num:
        return self.map(lambda a: np.swapaxes(a, -1, -2))


def _num(x) -> Num:
    return x if isinstance(x, Num) else Num.of(x)


# ----- factor functions -----------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Fn:
    """A factor's function on float64 tensors, named by ``key`` (equal keys, equal functions); ``strip`` (a, (c0, c1)):
    analytic on |Im z| < a with |f(z)| <= c0 + c1 |z|; ``prime``: its derivative where declared (else autograd, its
    strip by Cauchy's estimate)."""
    key: tuple
    fn: Callable
    strip: tuple
    prime: Fn | None = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.fn(torch.from_numpy(np.ascontiguousarray(x, dtype=float))).detach().numpy()

    def derivative(self) -> Fn:
        if self.prime is not None:
            return self.prime
        a, (c0, c1) = self.strip
        rho = a / 2 if math.isfinite(a) else 1.0        # a disc of radius rho inside the strip
        return Fn(("d", self.key), _autograd(self.fn), (a - rho, ((c0 + c1 * rho) / rho, c1 / rho)))


def _autograd(fn: Callable) -> Callable:
    def derivative(x: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            leaf = x if x.requires_grad else x.detach().requires_grad_(True)
            y = fn(leaf)
            (g,) = torch.autograd.grad(y.sum(), leaf, create_graph=True, allow_unused=True) if y.requires_grad \
                else (None,)
        return torch.zeros_like(x) if g is None else g
    return derivative


IDENTITY = Fn(("identity",), lambda x: x, (math.inf, (0.0, 1.0)),
              Fn(("one",), torch.ones_like, (math.inf, (1.0, 0.0))))


def activation(name: str, where: str) -> Fn:
    """The registry activation ``name`` as a factor, refused without a declared strip (kinked or not known analytic)."""
    strip = ACTIVATIONS[name].strip
    if strip is None:
        raise KernelRefused(f"{where}: activation {name} declares no analytic strip (kinked or not known analytic), so "
                            "no expectation of it has a bounded quadrature")
    a, phi, dphi = strip
    return Fn(("act", name), lambda x: torch_ops.act(x, name), (a, phi),
              Fn(("act'", name), _autograd(lambda x: torch_ops.act(x, name)), (a, dphi)))


def _product(fns: list[Fn], where: str) -> Fn:
    """The product of factors on one argument; refused when two grow (no linear bound)."""
    if len(fns) == 1:
        return fns[0]
    growing = [f for f in fns if f.strip[1][1]]
    if len(growing) > 1:
        raise KernelRefused(f"{where}: a product of {len(growing)} factors growing linearly on one Gaussian argument "
                            "has no linear bound on its strip")
    c0 = math.prod(f.strip[1][0] for f in fns if f not in growing)
    lead = growing[0].strip[1] if growing else (1.0, 0.0)

    def fn(x):
        out = fns[0].fn(x)
        for f in fns[1:]:
            out = out * f.fn(x)
        return out
    return Fn(("prod", *sorted(f.key for f in fns)), fn,
              (min(f.strip[0] for f in fns), (c0 * lead[0], c0 * lead[1])))


# ----- Gaussian leaves and expressions --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Regroup:
    """A growing axis ``fine`` read as ``coarse`` x ``copies`` (a reshape or a repeat): coordinate i of ``fine`` is
    entry k of coordinate b of ``coarse``, i = b copies + k where ``inner`` (the growing axis outer), else
    i = k |coarse| + b."""
    fine: Dim
    coarse: Dim
    copies: int
    inner: bool


class Family:
    """Jointly Gaussian leaves at each coordinate of the growing axis ``dim``, independent of every other family,
    ``cov`` over its rows (coefficients); another use of its matrix appends rows (`extend`). ``why``: a placeholder for
    a part whose order is derived and whose law is not (why not): any covariance of it refuses (`Recursion.underived`).
    ``source``, ``relation``: ``source``'s leaves read across a `Regroup` (its covariance, live): ("copy", regroup, k)
    at entry k of each coarse coordinate; ("neighbour", regroup, j) at entry j of the group of a fine coordinate that
    is entry 0 (a merge's representative); ("lift", regroup, None) at a fine coordinate's coarse one (its group's)."""

    def __init__(self, dim, why: str | None = None, source: Family | None = None, relation: tuple | None = None):
        self.dim, self.why, self.source, self.relation = dim, why, source, relation
        self._cov = Num.of(np.zeros((0, 0)))
        self.sources: list = []         # what each block of rows is the image of, for the next block's cross terms

    @property
    def cov(self) -> Num:
        return self._cov if self.source is None else self.source.cov

    def extend(self, block: Num, cross: Num) -> np.ndarray:
        """Append rows with covariance ``block`` and ``cross`` (new rows x old rows); their indices."""
        old = self._cov.v.shape[0]
        top = Num(np.concatenate((self._cov.v, cross.v.T), 1), np.concatenate((self._cov.e, cross.e.T), 1))
        bottom = Num(np.concatenate((cross.v, block.v), 1), np.concatenate((cross.e, block.e), 1))
        self._cov = Num(np.concatenate((top.v, bottom.v)), np.concatenate((top.e, bottom.e)))
        return np.arange(old, old + block.v.shape[0])


class Gauss:
    """A centred Gaussian per row: sum over families of a coefficient matrix (rows x the family's rows) times its
    leaves."""

    def __init__(self, parts: dict):
        self.parts = parts
        self._gathered: dict = {}

    @staticmethod
    def leaf(family: Family, columns: np.ndarray) -> Gauss:
        a = np.zeros((len(columns), columns[-1] + 1))
        a[np.arange(len(columns)), columns] = 1.0
        return Gauss({family: Num.of(a)})

    def scale(self, c: Num) -> Gauss:
        return Gauss({f: a * Num(c.v[:, None], c.e[:, None]) for f, a in self.parts.items()})

    def __add__(self, o: Gauss) -> Gauss:
        parts = dict(self.parts)
        for f, a in o.parts.items():
            parts[f] = _pad_add(parts[f], a) if f in parts else a
        return Gauss(parts)

    def gather(self, index: np.ndarray) -> Gauss:
        """Row ``index[i]`` at row i (memoised: one argument stays one object)."""
        key = index.tobytes()
        if key not in self._gathered:
            self._gathered[key] = Gauss({f: a.map(lambda m: m[index]) for f, a in self.parts.items()})
        return self._gathered[key]

    def cov(self, o: Gauss, diagonal: bool = False) -> Num:
        """Cov(self(i), o(j)) over rows (``diagonal``: i = j only); refused on a placeholder."""
        why = next((f.why for f in (*self.parts, *o.parts) if f.why), None)
        if why is not None:
            raise KernelRefused(why)
        out = None
        for f, a in self.parts.items():
            if f not in o.parts:
                continue
            b = o.parts[f]
            sigma = f.cov.map(lambda c: c[:a.v.shape[1], :b.v.shape[1]])
            left = a @ sigma
            term = (left * b).map(lambda m: m.sum(1)) if diagonal else left @ b.T
            out = term if out is None else out + term
        rows = self.rows
        return Num.of(np.zeros(rows if diagonal else (rows, o.rows))) if out is None else out

    @property
    def rows(self) -> int:
        return next(iter(self.parts.values())).v.shape[0]

    @property
    def families(self) -> set:
        return set(self.parts)

    @property
    def underived(self) -> str | None:
        return next((f.why for f in self.parts if f.why), None)


def _pad_add(a: Num, b: Num) -> Num:
    width = max(a.v.shape[1], b.v.shape[1])

    def pad(x: Num) -> Num:
        return x.map(lambda m: np.pad(m, ((0, 0), (0, width - m.shape[1]))))
    return pad(a) + pad(b)


# ----- laws over rows -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Term:
    """c(row) prod_k f_k(G_k(row))."""
    coef: Num
    factors: tuple = ()          # (Fn, Gauss) pairs

    def gather(self, index: np.ndarray) -> Term:
        return Term(self.coef.map(lambda c: c[index]), tuple((f, g.gather(index)) for f, g in self.factors))


@dataclass(frozen=True)
class Law:
    """A tensor at init: its tape ``axes``, ``grow`` the growing axis its coordinates are i.i.d. along (None: a
    deterministic tensor), ``sizes`` of its other axes (its rows, in order), its leading exponent ``exp`` in r (None:
    exactly zero) and the terms of that order's coefficient; ``below`` bounds the order of the parts it does not carry
    that need not be proportional to it (dropped beside a higher order by a sum or a stack, or read as zero by a
    kernel: a softmax of sub-r^0 scores), carried through every map (None: none)."""
    axes: tuple
    sizes: tuple
    grow: Dim | None
    exp: Fraction | None
    terms: tuple = ()
    below: Fraction | None = None

    @property
    def rows(self) -> int:
        return math.prod(self.sizes)

    @property
    def row_axes(self) -> tuple:
        return tuple(a for a in self.axes if a != self.grow)

    def zero(self) -> Law:
        return Law(self.axes, self.sizes, self.grow, None)

    @staticmethod
    def constant(values: np.ndarray, axes: tuple, exp=Fraction(0)) -> Law:
        """A deterministic tensor (``values`` over ``axes``)."""
        return Law(tuple(axes), tuple(values.shape), None, Fraction(exp), (Term(Num.of(values.reshape(-1))),))

    def values(self) -> Num:
        """A deterministic tensor's coefficient over its rows (0 where exactly zero; one along its growing axis)."""
        if not self.constant_terms:
            raise ValueError("values of a random tensor")
        out = Num.of(np.zeros(self.rows))
        for t in self.terms:
            out = out + t.coef
        return out.map(lambda v: v.reshape(self.sizes))

    def scale(self, c: float, exp=Fraction(0)) -> Law:
        if self.exp is None or c == 0:
            return self.zero()
        return Law(self.axes, self.sizes, self.grow, self.exp + exp,
                   tuple(Term(t.coef * c, t.factors) for t in self.terms), _shift(self.below, exp))

    def times(self, c: Num, exp: Fraction) -> Law:
        """Times a deterministic per-row coefficient ``c`` at ``exp`` (exactly zero terms dropped)."""
        terms = tuple(u for u in (Term(t.coef * c, t.factors) for t in self.terms) if u.coef.v.any() or u.coef.e.any())
        if self.exp is None or not terms:
            return self.zero()
        return Law(self.axes, self.sizes, self.grow, self.exp + exp, terms, _shift(self.below, exp))

    def __add__(self, o: Law) -> Law:
        if self.axes != o.axes:
            raise KernelRefused(f"a sum of tensors on axes {self.axes} and {o.axes}")
        grow = self.grow if self.grow is not None else o.grow
        if o.exp is None or self.exp is not None and self.exp > o.exp:
            return Law(self.axes, self.sizes, grow, self.exp, self.terms, _top(self.below, o.exp, o.below))
        if self.exp is None or o.exp > self.exp:
            return Law(o.axes, o.sizes, grow, o.exp, o.terms, _top(o.below, self.exp, self.below))
        return Law(self.axes, self.sizes, grow, self.exp, self.terms + o.terms, _top(self.below, o.below))

    def __mul__(self, o: Law) -> Law:
        if self.axes != o.axes:
            raise KernelRefused(f"a product of tensors on axes {self.axes} and {o.axes}")
        grow = self.grow if self.grow is not None else o.grow
        if self.exp is None or o.exp is None:
            return Law(self.axes, self.sizes, grow, None)
        return Law(self.axes, self.sizes, grow, self.exp + o.exp,
                   tuple(Term(a.coef * b.coef, a.factors + b.factors) for a in self.terms for b in o.terms),
                   _product_below(self, o))

    def apply(self, fn: Fn, where: str) -> Law:
        """fn of a Gaussian at r^0 (an exactly zero input: fn(0)); refused for anything else."""
        if self.exp is None:
            value = float(fn(np.zeros(1))[0])
            return Law(self.axes, self.sizes, self.grow, Fraction(0) if value else None,
                       (Term(Num.of(np.full(self.rows, value))),) if value else ())
        g = self.gaussian
        if g is None:
            raise KernelRefused(f"{where}: its input is not a centred Gaussian, so its pair law is not its covariance")
        if self.exp != 0:
            raise KernelRefused(f"{where}: its input is of order r^{self.exp}, not r^0: its expansion in r is not "
                                "derived here")
        return Law(self.axes, self.sizes, self.grow, Fraction(0), (Term(Num.of(np.ones(self.rows)), ((fn, g),)),),
                   self.below)

    @cached_property
    def gaussian(self) -> Gauss | None:
        """The centred Gaussian this is (every term one identity factor), else None; one object: one argument."""
        if self.grow is None or self.exp is None or any(len(t.factors) != 1 or t.factors[0][0] is not IDENTITY
                                                        for t in self.terms):
            return None
        out = None
        for t in self.terms:
            g = t.factors[0][1].scale(t.coef)
            out = g if out is None else out + g
        return out

    def merged(self) -> Law:
        """Terms of one identity factor each as one term (a linear mix of Gaussian rows is one Gaussian)."""
        if len(self.terms) < 2 or self.exp is None or any(len(t.factors) != 1 or t.factors[0][0] is not IDENTITY
                                                          for t in self.terms):
            return self
        g = None
        for t in self.terms:
            part = t.factors[0][1].scale(t.coef)
            g = part if g is None else g + part
        return Law(self.axes, self.sizes, self.grow, self.exp, (Term(Num.of(np.ones(self.rows)), ((IDENTITY, g),)),),
                   self.below)

    def renamed(self, old, new) -> Law:
        """The axis ``old`` called ``new`` (same rows)."""
        return replace(self, axes=tuple(new if a == old else a for a in self.axes))

    def ones(self) -> Law:
        """The constant 1 on this law's rows and particle."""
        return Law(self.axes, self.sizes, self.grow, Fraction(0), (Term(Num.of(np.ones(self.rows))),))

    @property
    def underived(self) -> str | None:
        """Why its leading coefficient is not derived where it holds a placeholder (`Recursion.underived`), else None."""
        return next((g.underived for t in self.terms for _, g in t.factors if g.underived), None)

    def generic(self, why: str | None = None) -> Law:
        """A Gaussian of this law's shape and order, its rows independent (a fresh family, a placeholder's where ``why``
        is given): where only the order is read, it stands for any law of it."""
        family = Family(self.grow, why)
        columns = family.extend(Num.of(np.eye(self.rows)), Num.of(np.zeros((self.rows, 0))))
        return Law(self.axes, self.sizes, self.grow, self.exp, (Term(Num.of(np.ones(self.rows)),
                                                                     ((IDENTITY, Gauss.leaf(family, columns)),)),),
                   self.below)

    @property
    def constant_terms(self) -> bool:
        return all(not t.factors for t in self.terms)

    def gather(self, index: np.ndarray, axes: tuple, sizes: tuple, grow) -> Law:
        """Row ``index[i]`` at row i of a tensor on ``axes``."""
        return Law(tuple(axes), tuple(sizes), grow, self.exp, tuple(t.gather(index) for t in self.terms), self.below)

    @staticmethod
    def stack(laws: list[Law]) -> Law:
        """Along a new leading row axis "use" (each law's lower orders dropped beside the leading one)."""
        live = [x for x in laws if x.exp is not None]
        first = laws[0]
        top = max((x.exp for x in live), default=None)
        terms = []
        for u, x in enumerate(laws):
            if x.exp is None or x.exp != top:
                continue
            index = np.arange(x.rows)
            for t in x.terms:
                coef = np.zeros((len(laws), x.rows))
                error = np.zeros_like(coef)
                coef[u], error[u] = t.coef.v, t.coef.e
                full = np.concatenate([np.full(x.rows, -1) if v != u else index for v in range(len(laws))])
                terms.append(Term(Num(coef.reshape(-1), error.reshape(-1)),
                                  tuple((f, _rows_at(g, full)) for f, g in t.factors)))
        return Law(("use", *first.axes), (len(laws), *first.sizes), first.grow, top, tuple(terms),
                   _top(*(x.below for x in live), *(x.exp for x in live if x.exp != top)))


def _top(*orders) -> Fraction | None:
    """The highest of ``orders`` (None: none given)."""
    return max((o for o in orders if o is not None), default=None)


def _shift(order: Fraction | None, by: Fraction | None) -> Fraction | None:
    return None if order is None or by is None else order + by


def _product_below(a: Law, b: Law) -> Fraction | None:
    """`Law.below` of a b (both nonzero)."""
    return _top(_shift(a.below, b.exp), _shift(b.below, a.exp), _shift(a.below, b.below))


def _rows_at(g: Gauss, index: np.ndarray) -> Gauss:
    """g's row index[i] at row i, zero where index[i] < 0."""
    keep = index >= 0
    return Gauss({f: a.map(lambda m: np.where(keep[:, None], m[np.maximum(index, 0)], 0.0))
                  for f, a in g.parts.items()})


# ----- expectations ---------------------------------------------------------------------------------------------------

def _blocks(args: list) -> list[list[int]]:
    """Indices of ``args`` ((side, Gauss) pairs) grouped into blocks sharing no family."""
    blocks: list[tuple[set, list[int]]] = []
    for i, (_, g) in enumerate(args):
        fams, members = set(g.families), [i]
        for block in [b for b in blocks if b[0] & fams]:
            blocks.remove(block)
            fams |= block[0]
            members = block[1] + members
        blocks.append((fams, members))
    return [sorted(m) for _, m in blocks]


def _isserlis(cov: Num, mult: list[int]) -> Num:
    """E[prod X_k^mult_k] for centred Gaussians of covariance ``cov``; its error first order (it is linear in each
    pair's covariance: the derivative is the product without that pair)."""
    index = np.repeat(np.arange(len(mult)), mult)
    big = cov.map(lambda c: c[..., index[:, None], index[None, :]])
    value = expectation.isserlis(big.v)
    error = np.zeros_like(value)
    n = len(index)
    if big.e.any():
        for p in range(n):
            for q in range(p + 1, n):
                rest = [k for k in range(n) if k not in (p, q)]
                partial = expectation.isserlis(big.v[..., rest][..., rest, :]) if rest else np.ones_like(value)
                error = error + np.abs(partial) * big.e[..., p, q]
    return Num(value, error)


def _trapezoid(fns: list[Fn], cov: Num, memo: dict) -> Num:
    """E[prod_k fns[k](X_k)], X ~ N(0, cov) (k <= 2), with the quadrature's bound and the covariance's error to first
    order: by Price, d/dC_pq = E[d_p d_q F] (1/2 E[d_p^2 F] on the diagonal), bounded by its factors' envelopes."""
    value, error = _quadrature(fns, cov.v, memo)
    for p in range(len(fns)):
        for q in range(p, len(fns)):
            if cov.e[..., p, q].any():
                ds = [f.derivative() if i == p else f for i, f in enumerate(fns)]
                ds[q] = ds[q].derivative()
                error = error + (0.5 if p == q else 1.0) * _envelope(ds, cov.v) * cov.e[..., p, q]
    return Num(value, error)


def _envelope(fns: list[Fn], cov: np.ndarray) -> np.ndarray:
    """A bound on E[prod_k |fns[k](X_k)|] (k <= 2) from each factor's strip bound c0 + c1 |x| on the real line:
    E|X| = sqrt(2 / pi) sigma, E|X Y| <= sigma_X sigma_Y."""
    sigma = np.sqrt(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1), 0.0))
    first = [(f.strip[1][0], f.strip[1][1] * sigma[..., k]) for k, f in enumerate(fns)]
    if len(fns) == 1:
        (c0, c1), = first
        return c0 + c1 * math.sqrt(2 / math.pi)
    (a0, a1), (b0, b1) = first
    return a0 * b0 + (a0 * b1 + a1 * b0) * math.sqrt(2 / math.pi) + a1 * b1


def _quadrature(fns: list[Fn], cov: np.ndarray, memo: dict) -> tuple[np.ndarray, np.ndarray]:
    """`expectation.trapezoid` over a batch of covariances, each distinct one once (``memo``: (functions, covariance)
    -> (value, error), across calls), in chunks of `CHUNK`."""
    k = cov.shape[-1]
    flat = cov.reshape(-1, k * k)
    if k == 2 and fns[0].key == fns[1].key:     # one function twice: the arguments' order is free
        swap = flat[:, 0] > flat[:, 3]
        flat = np.where(swap[:, None], flat[:, [3, 2, 1, 0]], flat)
    unique, inverse = np.unique(flat, axis=0, return_inverse=True)
    keys = [(tuple(f.key for f in fns), row.tobytes()) for row in unique]
    todo = [i for i, key in enumerate(keys) if key not in memo]
    for start in range(0, len(todo), CHUNK):
        part = todo[start:start + CHUNK]
        value, error = expectation.trapezoid([(f, f.strip) for f in fns], unique[part].reshape(-1, k, k), TOL)
        memo.update({keys[i]: pair for i, pair in zip(part, zip(value, error))})
    value, error = (np.array([memo[key][i] for key in keys]) for i in (0, 1))
    shape = cov.shape[:-2]
    return value[inverse.reshape(-1)].reshape(shape), error[inverse.reshape(-1)].reshape(shape)


class Quadrature:
    """The bounded expectation backend: a block of identity factors by Isserlis, of at most two arguments by the
    trapezoid rule (each distinct integral once: ``memo``); refused beyond (no bounded quadrature)."""

    def __init__(self):
        self.memo: dict = {}

    def mean(self, fns: list[list[Fn]], cov: Num) -> Num:
        """E[prod_k prod fns[k](X_k)], X ~ N(0, cov) per row pair (cov: (..., k, k))."""
        if all(f is IDENTITY for fs in fns for f in fs):
            return _isserlis(cov, [len(fs) for fs in fns])
        if len(fns) > 2:
            raise KernelRefused(f"an expectation over a block of {len(fns)} jointly Gaussian arguments with a "
                                f"nonlinear factor: no bounded quadrature at dimension {len(fns)}")
        where = f"an expectation over {len(fns)} jointly Gaussian arguments"
        return _trapezoid([_product(fs, where) for fs in fns], cov, self.memo)


class Recursion:
    """The kernel recursion of one graph at init on a `LimitModel`'s conventions (its hyper, init scales, factors,
    layout, blocks; its own forward is not run), over ``batch`` x ``positions`` rows; ``backend``: its expectations'
    (default: its own `Quadrature`)."""

    def __init__(self, limit: LimitModel, batch: int, positions: int, backend=None):
        self.limit, self.batch, self.positions = limit, batch, positions
        self.backend = Quadrature() if backend is None else backend
        self.families: dict[tuple, Family] = {}
        self._readings: dict = {}                 # families and arguments read across a `Regroup`
        self._merges: list = []                   # (regroup, arguments, slices) of each merge
        self.records: dict[str, list] = {}       # the last backward's: parameter -> per use its factors or refusal
        self.values: dict[tuple, Law | KernelRefused] = {}
        self.ran: list = []                       # (op, layer, block) in forward order
        self.dropped: dict[tuple, Fraction] = {}  # (tensor, layer) -> the order of its CLT fluctuation dropped below r^0

    # ----- conventions ------------------------------------------------------------------------------------------------
    def size(self, axis) -> int:
        if axis == "B":
            return self.batch
        if axis in ("P", "K"):         # query and key positions
            return self.positions
        return self.limit.layout.base[axis.name]

    def grows(self, axis) -> bool:
        return isinstance(axis, Dim) and self.limit.layout.grows(axis)

    def shaped(self, axes: tuple) -> tuple[Dim | None, tuple]:
        """(the growing axis, the other axes' sizes) of a tensor on ``axes``; refused with two growing axes."""
        grows = [a for a in axes if self.grows(a)]
        if len(grows) > 1:
            raise KernelRefused(f"a tensor on {len(grows)} growing axes {[a.name for a in grows]}: its coordinates are "
                                "not one particle")
        return (grows[0] if grows else None), tuple(self.size(a) for a in axes if not self.grows(a))

    def zero(self, axes: tuple) -> Law:
        grow, sizes = self.shaped(axes)
        return Law(tuple(axes), sizes, grow, None)

    def axes(self, tensor) -> tuple:
        return self.limit.act_axes(tensor)

    def factor(self, op):
        return self.limit.factor(op)

    @cached_property
    def facts(self):
        """The limit graph's dependence facts at init (`measurable.analyse`)."""
        from ..measurable import analyse
        return analyse(self.limit.graph)

    # ----- expectations over a particle -----------------------------------------------------------------------------
    def expect(self, a: Law, b: Law, diagonal: bool = False) -> Num:
        """E[a(i) b(j)]'s coefficients over row pairs (``diagonal``: i = j, the same rows); a and b on one particle (or
        either deterministic)."""
        if a.grow is not None and b.grow is not None and a.grow != b.grow:
            raise ValueError(f"expectation across particles {a.grow.name} and {b.grow.name}")
        shape = (a.rows,) if diagonal else (a.rows, b.rows)
        out = Num.of(np.zeros(shape))
        for ta in a.terms:
            for tb in b.terms:
                mean = self._mean(ta.factors, tb.factors, diagonal, shape)
                ca, cb = (ta.coef, tb.coef) if diagonal else (ta.coef.map(lambda c: c[:, None]),
                                                                tb.coef.map(lambda c: c[None, :]))
                out = out + ca * cb * mean
        return out

    def _mean(self, fa: tuple, fb: tuple, diagonal: bool, shape: tuple) -> Num:
        """E[prod fa(G(i)) prod fb(G'(j))] over row pairs: the product of its independent blocks' means."""
        args, fns, seen = [], [], {}     # one argument per (side, Gauss): its factors multiply
        for side, factors in (("a", fa), ("b", fb)):
            for fn, g in factors:
                key = ("a" if diagonal else side, id(g))
                if key not in seen:
                    seen[key] = len(args)
                    args.append((key[0], g))
                    fns.append([])
                fns[seen[key]].append(fn)
        out = Num.of(np.ones(shape))
        for block in sorted(_blocks(args), key=lambda b: not all(f is IDENTITY for i in b for f in fns[i])):
            mean = self.backend.mean([fns[i] for i in block],
                                     self._block_cov([args[i] for i in block], diagonal, shape))
            out = out * mean
            if not out.v.any() and not out.e.any():
                return out
        return out

    def _block_cov(self, args: list, diagonal: bool, shape: tuple) -> Num:
        k = len(args)
        v, e = np.zeros((*shape, k, k)), np.zeros((*shape, k, k))
        for p, (sp, gp) in enumerate(args):
            for q in range(p, k):
                sq, gq = args[q]
                if diagonal or sp == sq:        # one row: its own covariance, broadcast over the other side's
                    c = gp.cov(gq, diagonal=True)
                    if not diagonal:
                        c = c.map(lambda x: x[:, None] if sp == "a" else x[None, :])
                else:                           # arguments are listed side a first
                    c = gp.cov(gq)
                for (i, j) in ((p, q), (q, p)):
                    v[..., i, j] = np.broadcast_to(c.v, shape)
                    e[..., i, j] = np.broadcast_to(c.e, shape)
        return Num(v, e)

    def gram(self, a: Law, b: Law, over: tuple) -> tuple[Num, Fraction | None]:
        """(coefficient, exponent) of sum over the ``over`` axes of a b over the other axes' row pairs: over a growing
        axis n E (n = base r), over fixed ones the exact sum."""
        if a.exp is None or b.exp is None:
            return Num.of(np.zeros((math.prod(s for x, s in zip(a.row_axes, a.sizes) if x not in over),
                                    math.prod(s for x, s in zip(b.row_axes, b.sizes) if x not in over)))), None
        particle = a.grow if a.grow is not None else b.grow
        if particle is not None and particle not in over:
            raise ValueError(f"a gram not over the particle {particle.name}")
        fixed = [x for x in over if x != particle]
        ia, ib = [a.row_axes.index(x) for x in fixed], [b.row_axes.index(x) for x in fixed]
        keep_a = [i for i in range(len(a.sizes)) if i not in ia]
        keep_b = [i for i in range(len(b.sizes)) if i not in ib]
        letters = "abcdefghijklmnopqrstuvwxyz"
        sa = [letters[i] for i in range(len(a.sizes))]
        sb = [letters[len(a.sizes) + i] for i in range(len(b.sizes))]
        for i, j in zip(ia, ib):
            sb[j] = sa[i]
        out = "".join(sa[i] for i in keep_a) + "".join(sb[i] for i in keep_b)
        shape = (math.prod(a.sizes[i] for i in keep_a), math.prod(b.sizes[i] for i in keep_b))
        if particle is None and a.constant_terms and b.constant_terms:      # two deterministic tensors: no row pairs
            va, vb = a.values(), b.values()

            def product(x, y):
                return np.einsum(f"{''.join(sa)},{''.join(sb)}->{out}", x, y).reshape(shape)
            g = Num(product(va.v, vb.v), product(np.abs(va.v), vb.e) + product(va.e, np.abs(vb.v))
                    + product(va.e, vb.e))
        else:
            def contract(m):
                return np.einsum(f"{''.join(sa)}{''.join(sb)}->{out}", m.reshape(*a.sizes, *b.sizes)).reshape(shape)
            g = self.expect(a, b).map(contract)
        exp = a.exp + b.exp
        if particle is not None:
            g, exp = g * self.limit.layout.base[particle.name], exp + 1
        return g, exp

    # ----- what a primitive's `kernel` uses --------------------------------------------------------------------------
    def image(self, key: tuple, dim: Dim, x: Law, over: tuple, variance: float, exp: Fraction, axes: tuple) -> Law:
        """The image of ``x`` under a Gaussian matrix (entry variance ``variance`` r^(2 ``exp``)) contracted over its
        ``over`` axes: family ``key`` (its new coordinates along ``dim``) extended by these rows, jointly Gaussian with
        its earlier images; a tensor on ``axes`` (``x``'s other rows, then the matrix's fixed output axes, whose
        entries are independent matrices: covariance kron(gram, I)). A placeholder's image is one at its order."""
        if x.exp is None or variance == 0:
            return self.zero(axes)
        grow, sizes = self.shaped(axes)
        rows, kept = [a for a in axes if a != grow], [a for a in x.row_axes if a not in over]
        if grow != dim or rows[:len(kept)] != kept or set(rows[len(kept):]) & set(x.row_axes):
            raise ValueError(f"{key[0]}: an image of rows {x.row_axes} less {over} onto {axes}")
        if x.underived is not None:
            return self.underived(axes, exp + x.exp + Fraction(int(x.grow is not None), 2), x.underived)
        eye = np.eye(math.prod(sizes[len(kept):]))
        family = self.families.setdefault(key, Family(dim))
        block, e = self.gram(x, x, over)
        crosses = []
        for source, e_source in family.sources:
            if e_source != e:
                raise KernelRefused(f"{key[0]}: its uses' inputs are of different orders r^{e_source}, r^{e}: one "
                                    "family's leaves are normalised at one order")
            crosses.append(self.gram(x, source, over)[0])
        cross = Num(np.concatenate([c.v for c in crosses], 1), np.concatenate([c.e for c in crosses], 1)) \
            if crosses else Num.of(np.zeros((block.v.shape[0], 0)))
        columns = family.extend(*(Num(np.kron(m.v, eye), np.kron(m.e, eye)) * variance for m in (block, cross)))
        family.sources.append((x, e))
        return Law(tuple(axes), sizes, dim, exp + e / 2, (Term(Num.of(np.ones(len(columns))),
                                                           ((IDENTITY, Gauss.leaf(family, columns)),)),),
                   _shift(x.below, exp + e / 2 - x.exp))

    def underived(self, axes: tuple, exp: Fraction, why: str) -> Law:
        """A placeholder on ``axes`` at order (at most) r^``exp`` whose law is not derived (``why``): it keeps its order
        through the recursion, is dropped beside a higher order, and refuses where a covariance reads it."""
        grow, sizes = self.shaped(axes)
        return Law(tuple(axes), sizes, grow, Fraction(exp)).generic(why)

    def vector(self, op, layer: int, axes: tuple) -> Law:
        """A parameter read without a matrix (a gain, a bias) at init on ``axes``: zero, a Gaussian draw (one family),
        or a constant along its growing axis."""
        from ..primitives.base import weight_std
        from ..primitives.linear import drawn
        key = self.limit._param_key(op, layer)
        node = self.limit.params[key]
        init = self.limit.init[op.param.name]
        p_axes = tuple(node.axes)
        if init is None or node.value.is_zero:
            return self.zero(axes)
        coef = node.value.terms[init.exp].coef.double().numpy()
        grow, sizes = self.shaped(p_axes)
        if key in self.limit.layout.sources:
            if not drawn(op.param):
                raise KernelRefused(f"parameter {op.param.name}: a random init that is not a Gaussian draw")
            if sizes:
                raise KernelRefused(f"parameter {op.param.name}: a random init on fixed axes {sizes} (a random fixed "
                                    "tensor at r^0: an integral over its entries)")
            family = self.families.setdefault(("init", key), Family(grow))
            if not family.cov.v.size:
                family.extend(Num.of([[weight_std(op, self.limit.ctx) ** 2]]), Num.of(np.zeros((1, 0))))
            leaf = Gauss.leaf(family, np.array([0]))
            law = Law(p_axes, (), grow, init.exp, (Term(Num.of([1.0]), ((IDENTITY, leaf),)),))
        else:
            if grow is not None:
                along = p_axes.index(grow)
                first = np.take(coef, [0], axis=along)
                if not np.array_equal(np.broadcast_to(first, coef.shape), coef):
                    raise KernelRefused(f"parameter {op.param.name}: a deterministic init varying along its growing "
                                        f"axis {grow.name}")
                coef = np.squeeze(first, along)
            law = Law(p_axes, sizes, grow, init.exp, (Term(Num.of(coef.reshape(-1))),))
        return self.onto(law, axes)

    def onto(self, law: Law, axes: tuple) -> Law:
        """``law`` broadcast onto ``axes`` (a superset of its axes, in any order)."""
        axes = tuple(axes)
        if law.axes == axes:
            return law
        grow, sizes = self.shaped(axes)
        if any(a not in axes for a in law.axes) or law.grow is not None and law.grow != grow:
            raise KernelRefused(f"a tensor on {law.axes} broadcast onto {axes}")
        rows = [a for a in axes if a != grow]
        source = np.arange(law.rows).reshape(law.sizes).transpose([law.row_axes.index(a) for a in rows
                                                                   if a in law.row_axes])
        source = source.reshape([s if a in law.row_axes else 1 for a, s in zip(rows, sizes)])
        return law.gather(np.broadcast_to(source, sizes).reshape(-1), axes, sizes, grow)

    def paired(self, law: Law, axes: tuple, at: str) -> Law:
        """A tensor over positions "P" on (query "P", key "K") pair ``axes``, its position read at ``at``."""
        return self.onto(law.renamed("P", at), axes)

    def reduce(self, law: Law, axes: tuple) -> Law:
        """``law`` summed over the axes not in ``axes`` (onto their order): fixed ones exactly, the growing one n E."""
        axes = tuple(axes)
        if law.axes == axes or law.exp is None:
            return law if law.axes == axes else self.zero(axes)
        if law.grow is not None and law.grow not in axes:
            mean = self.expect(law, law.ones(), diagonal=True) * self.limit.layout.base[law.grow.name]
            law = Law(law.row_axes, law.sizes, None, law.exp + 1, (Term(mean),), _shift(law.below, Fraction(1)))
        out = None
        summed = [a for a in law.row_axes if a not in axes]
        kept = [a for a in law.row_axes if a in axes]
        grid = np.arange(law.rows).reshape(law.sizes)
        grid = grid.transpose([law.row_axes.index(a) for a in kept + summed])
        grid = grid.reshape(math.prod(law.sizes[law.row_axes.index(a)] for a in kept), -1)
        target = tuple(a for a in law.axes if a in axes)
        sizes = tuple(law.sizes[law.row_axes.index(a)] for a in kept)
        for column in grid.T:
            part = law.gather(column, target, sizes, law.grow)
            out = part if out is None else out + part
        return self.onto(out, axes)

    def lln(self, law: Law, axes: tuple) -> Law | None:
        """``law`` summed onto ``axes`` (`reduce`: its particle's sum n E at r^(exp + 1)); None where that mean is exactly
        zero over every row (what then leads: `fluctuation`); refused within its error bound of zero."""
        out = self.reduce(law, axes)
        if law.grow is None or law.grow in axes or out.exp is None:
            return out
        v = out.values()
        if np.any(np.abs(v.v) > v.e):
            return out
        if v.v.any() or v.e.any():
            raise KernelRefused(f"a sum over {law.grow.name} whose mean is within its error bound of zero: whether it "
                                "or its CLT fluctuation leads is undetermined")
        return None

    @staticmethod
    def fluctuation(a: Law, b: Law) -> Fraction:
        """The order of sum over their particle of a b (both nonzero) where its mean is zero (`lln` None): its CLT
        fluctuation's, r^(e_a + e_b + 1/2), or above it the LLN term of the parts they do not carry (`Law.below`),
        whose correlation is not derived."""
        return _top(a.exp + b.exp + Fraction(1, 2), _shift(_product_below(a, b), Fraction(1)))

    def split(self, law: Law, axes: tuple, copies: int) -> Law:
        """``law`` with its growing axis split into a growing one and a fixed one of ``copies`` entries (a reshape
        [n] -> [n / copies, copies]; the result on ``axes``): entry k of a new coordinate is the old coordinate it
        regroups (`Regroup`), its families read as their copy k (`_coarse`). A placeholder in is one out at its
        order, as in `merge`, `repeated` and `summed_copies` (a regroup keeps the order)."""
        grow, sizes = self.shaped(axes)
        rows = [a for a in axes if a != grow]
        new = next(a for a in rows if a not in law.row_axes)
        if law.grow is None or grow is None or sorted(map(str, rows)) != sorted(map(str, (*law.row_axes, new))) \
                or self.size(new) != copies:
            raise ValueError(f"a split of {law.axes} onto {axes}")
        self._sized(law.grow, grow, copies, "split")
        if law.underived is not None:
            return self.underived(axes, law.exp, law.underived)
        regroup = Regroup(law.grow, grow, copies, axes.index(grow) < axes.index(new))
        grid = np.indices(sizes).reshape(len(sizes), -1)
        old = np.ravel_multi_index([grid[rows.index(a)] for a in law.row_axes], law.sizes)
        k = grid[rows.index(new)]
        terms = tuple(Term(t.coef.map(lambda c: c[old]), tuple((f, self._coarse(g, old, k, regroup)) for f, g in
                                                               t.factors)) for t in law.terms)
        return Law(tuple(axes), sizes, grow, law.exp, terms, law.below)

    def _sized(self, fine: Dim, coarse: Dim, copies: int, kind: str) -> None:
        """Refused unless the fine axis's base size is the coarse one's times ``copies`` (the reshape does not run)."""
        if self.limit.layout.base[fine.name] != self.limit.layout.base[coarse.name] * copies:
            raise KernelRefused(f"a {kind} between {fine.name} and {coarse.name} x {copies} at base sizes "
                                f"{self.limit.layout.base[fine.name]} and {self.limit.layout.base[coarse.name]}: the "
                                "reshape does not run at the base shape")

    def _derived(self, source: Family, kind: str, regroup: Regroup, index: int | None) -> Family:
        """``source``'s leaves read across ``regroup`` as `Family.relation` (kind, regroup, index) (memoised: one
        family per reading)."""
        key = (id(source), kind, regroup, index)
        if key not in self._readings:
            dim = regroup.coarse if kind == "copy" else regroup.fine
            self._readings[key] = (source, Family(dim, source.why, source, (kind, regroup, index)))
        return self._readings[key][1]

    def _coarse(self, g: Gauss, old: np.ndarray, k: np.ndarray, regroup: Regroup) -> Gauss:
        """g's fine row old[i] read at entry k[i] of a coarse coordinate (memoised: one argument per reading): a fine
        family as its copy k[i], a lift across ``regroup`` as its source (the coarse coordinate's own); refused for
        leaves shared or mixed across fine coordinates otherwise (their copies would not be independent)."""
        key = (id(g), old.tobytes(), k.tobytes(), regroup)
        if key not in self._readings:
            parts = {}
            for f, a in g.parts.items():
                rows = a.map(lambda m: m[old])
                kind = f.relation[0] if f.relation else None
                if kind == "lift" and f.relation[1] == regroup:
                    parts[f.source] = rows
                    continue
                if f.dim != regroup.fine or kind in ("lift", "neighbour"):
                    raise KernelRefused(
                        f"a regroup of {regroup.fine.name} into {regroup.coarse.name} x {regroup.copies}: its tensor "
                        + ("mixes the coordinates of a group of an earlier merge, and which coordinate each mixed one "
                           "is, is not tracked" if kind == "neighbour" else "holds leaves shared by groups of its "
                           "coordinates (a repeat or merge of another axis or layout)")
                        + ", so its copies are not independent")
                for c in np.unique(k):
                    keep = (k == c)[:, None]
                    parts[self._derived(f, "copy", regroup, int(c))] = rows.map(lambda m: np.where(keep, m, 0.0))
            self._readings[key] = (g, Gauss(parts))
        return self._readings[key][1]

    def _fine(self, g: Gauss, regroup: Regroup, merged: bool) -> Gauss:
        """g's coarse row read at a fine coordinate (memoised): every family lifted (shared by the coordinate's group)
        but copies across ``regroup``, which a merge (``merged``, read at entry 0) reads as their source (copy 0) or a
        neighbour; refused for those in a repeat (each fine coordinate is another copy) or across another layout."""
        key = (id(g), regroup, merged)
        if key not in self._readings:
            parts = {}
            for f, a in g.parts.items():
                if f.relation is None or f.relation[0] != "copy" or f.source.dim != regroup.fine:
                    parts[self._derived(f, "lift", regroup, None)] = a
                    continue
                if f.relation[1] != regroup or not merged:
                    raise KernelRefused(
                        f"a regroup of {regroup.coarse.name} x {regroup.copies} into {regroup.fine.name}: its tensor "
                        "holds copies of " + (f"{regroup.fine.name}'s coordinates split in another layout"
                                              if merged else "its coordinates, a different one at each repeat")
                        + ", so the fine coordinates are a mixture of laws, not one i.i.d. law")
                index = f.relation[2]
                parts[f.source if index == 0 else self._derived(f.source, "neighbour", regroup, index)] = a
            self._readings[key] = (g, Gauss(parts))
        return self._readings[key][1]

    def _read_fine(self, law: Law, regroup: Regroup, merged: bool) -> Law:
        """``law``'s arguments each read at a fine coordinate (`_fine`)."""
        return Law(law.axes, law.sizes, regroup.fine, law.exp, tuple(
            Term(t.coef, tuple((f, self._fine(g, regroup, merged)) for f, g in t.factors)) for t in law.terms),
            law.below)

    def repeated(self, law: Law, coarse: Dim, copies: int) -> Law:
        """``law`` (rows already on the fine axis) with each coordinate of ``coarse`` repeated ``copies`` times along
        its growing axis (torch.repeat_interleave: fine coordinate b copies + k is coarse b), its families lifted."""
        if law.underived is not None:
            return self.underived(law.axes, law.exp, law.underived)
        return self._read_fine(law, Regroup(law.grow, coarse, copies, True), merged=False)

    def merge(self, law: Law, axes: tuple) -> Law:
        """``law`` with one fixed row axis folded into its growing axis (a reshape [n, k] -> [n k]; the result on
        ``axes``), exact where every entry along the folded axis has one joint law with the fine axis's tensors
        (`_unlike`): the fine coordinates are then identically distributed, entry 0 represents them (`_fine`), and sums
        over them (n k) E are `split`'s transpose. Else refused: the merged coordinates are a mixture of laws."""
        grow, sizes = self.shaped(axes)
        rows = [a for a in axes if a != grow]
        gone = [a for a in law.row_axes if a not in rows]
        if law.grow is None or grow is None or len(gone) != 1 or len(rows) != len(law.row_axes) - 1 \
                or any(a not in law.row_axes for a in rows):
            raise ValueError(f"a merge of {law.axes} onto {axes}")
        gone, copies = gone[0], self.size(gone[0])
        self._sized(grow, law.grow, copies, "merge")
        if law.underived is not None:
            return self.underived(axes, law.exp, law.underived)
        regroup = Regroup(grow, law.grow, copies, law.axes.index(law.grow) < law.axes.index(gone))
        grid = np.indices(sizes).reshape(len(sizes), -1)
        slices = [np.ravel_multi_index([np.full(grid.shape[1], k) if a == gone else grid[rows.index(a)]
                                        for a in law.row_axes], law.sizes) for k in range(copies)]
        gausses = list({id(g): g for t in law.terms for _, g in t.factors}.values())
        why = self._unlike(law, gausses, slices, regroup)
        if why is not None:
            raise KernelRefused(f"a merge of the fixed axis {gone} into the growing axis {grow.name}: {why}, so the "
                                "merged coordinates are a mixture of laws, not one i.i.d. law")
        self._merges.append((regroup, gausses, slices))
        return self._read_fine(law.gather(slices[0], tuple(axes), sizes, grow), regroup, merged=True)

    def _unlike(self, law: Law, gausses: list, slices: list, regroup: Regroup) -> str | None:
        """Why the slices along the folded axis differ in joint law (None: alike, up to the round-off of the same sums,
        a few ulps relative to the largest entry): their coefficients, their arguments' covariances with each other and
        with earlier merges' across ``regroup``, or their copies' sources read (slice k's copy k is its coordinate's
        own: a Gaussian's covariance with its source's leaves)."""
        def same(a, b) -> bool:
            return np.allclose(a, b, rtol=0.0, atol=1e-13 * max(1.0, float(np.abs(a).max(initial=0.0))))

        def joint(g: Gauss, sg: list, h: Gauss, sh: list) -> bool:
            if not g.families & h.families:
                return True
            c = g.cov(h).v
            return all(same(c[np.ix_(sg[0], sh[0])], c[np.ix_(sg[k], sh[k])]) for k in range(1, len(sg)))
        if not all(same(t.coef.v[slices[0]], t.coef.v[s]) for t in law.terms for s in slices[1:]) \
                or not all(joint(g, slices, h, slices) for i, g in enumerate(gausses) for h in gausses[i:]):
            return "its slices have different pair laws (e.g. a rotation, mask or coefficient per slice)"
        for g in gausses:
            for source in {f.source for f in g.parts if f.relation and f.relation[:2] == ("copy", regroup)}:
                own = [self._own(g, source, regroup, k, slices[k]) @ source.cov.v for k in range(len(slices))]
                if not all(same(own[0], o) for o in own[1:]):
                    return ("its slices read the coordinates they regroup differently, so the merged coordinates are "
                            "not identically distributed jointly with the tensor it was split from")
        if not all(joint(g, slices, h, sh) for g in gausses for r, hs, sh in self._merges if r == regroup for h in hs):
            return "its slices have different joint laws with an earlier merge across the same regroup"
        return None

    def _own(self, g: Gauss, source: Family, regroup: Regroup, k: int, rows: np.ndarray) -> np.ndarray:
        """g's coefficients at ``rows`` on copy k of ``source`` (its coordinate's own leaves at slice k)."""
        out = np.zeros((len(rows), source.cov.v.shape[0]))
        a = g.parts.get(self._derived(source, "copy", regroup, k))
        if a is not None:
            out[:, :a.v.shape[1]] = a.v[rows]
        return out

    def summed_copies(self, law: Law, axes: tuple, copies: int) -> Law:
        """The sum over a coarse coordinate's ``copies`` repeats (torch.repeat_interleave) of ``law``'s fine coordinates
        (the transpose of `repeated`), on ``axes``: each read across the regroup (`_coarse`)."""
        grow, _ = self.shaped(axes)
        if law.underived is not None:
            return self.underived(axes, law.exp, law.underived)
        regroup = Regroup(law.grow, grow, copies, True)
        rows = np.arange(law.rows)
        out = None
        for k in range(copies):
            terms = tuple(Term(t.coef, tuple((f, self._coarse(g, rows, np.full(law.rows, k), regroup))
                                             for f, g in t.factors)) for t in law.terms)
            part = Law(tuple(axes), law.sizes, grow, law.exp, terms, law.below)
            out = part if out is None else out + part
        return out

    @staticmethod
    def slots(*grads: Callable[[], Law | None]) -> list:
        """Each input slot's gradient from its own thunk, a refusal kept to its slot."""
        out = []
        for grad in grads:
            try:
                out.append(grad())
            except KernelRefused as e:
                out.append(e)
        return out

    def record(self, op, layer: int, factors: list[tuple[Law, tuple]] | KernelRefused) -> None:
        """A use's gradient of its parameter per entry: summed over rows, the product of independent ``factors`` (a
        `Law` and the parameter axes it carries), or why it is refused. Each factor's Gaussian terms are merged
        (`Law.merged`: a gram of one coefficient matrix, positive semidefinite, where terms cancel); one whose particle
        is not a parameter axis is summed over it (`_summed`)."""
        if not isinstance(factors, KernelRefused):
            try:
                factors = [(self._summed(law.merged(), over, factors), over) for law, over in factors]
            except KernelRefused as e:
                factors = e
        self.records.setdefault(op.param.name, []).append(factors)

    def _summed(self, law: Law, over: tuple, factors: list) -> Law:
        """``law`` summed over its particle where the parameter does not carry it (`lln`: n E, deterministic); refused
        where that sum is CLT-led (a random fixed tensor at leading order), a placeholder, or shared by another factor
        (the sum of a product is not the product of sums)."""
        if law.grow is None or law.grow in over:
            return law
        if sum(f.grow == law.grow for f, _ in factors) > 1:
            raise KernelRefused(f"two gradient factors both summed over the particle {law.grow.name}")
        if law.underived is not None:
            raise KernelRefused(law.underived)
        out = self.lln(law, law.row_axes)
        if out is None:
            raise KernelRefused(f"a gradient summed over {law.grow.name}, not a parameter axis, whose mean is zero: its "
                                "CLT sum is a random fixed tensor at leading order (an integral over its law)")
        return out

    # ----- the passes ------------------------------------------------------------------------------------------------
    def forward(self, inputs: dict) -> None:
        """Every op's `kernel` in the executor's order (repeated blocks per layer), from the graph inputs' laws
        (``inputs``: name -> `Law`); a refusal is the value of what reads it."""
        limit = self.limit
        self.values.update({(name, 0): law if law.grow is not None or not any(map(self.grows, law.axes)) else
                            KernelRefused(f"graph input {name}: a deterministic tensor over a growing axis (its "
                                          "coordinates are not one i.i.d. law)") for name, law in inputs.items()})
        done = set()
        for op in limit.graph.ops:
            if op in done:
                continue
            if op in limit.in_block:
                stream = limit.in_block[op]
                for layer in range(limit.blocks_of(stream)):
                    for bop in limit.blocks[stream].ops:
                        self._run(bop, layer, stream)
                done.update(limit.blocks[stream].ops)
            else:
                self._run(op, 0, None)

    def _run(self, op, layer: int, block: str | None) -> None:
        xs = [self.values[self.limit._key(t, layer, block)] for t in op.inputs]
        refused = next((x for x in xs if isinstance(x, KernelRefused)), None)
        name = f"{op.output.name}@{layer}"
        try:
            out = refused or of(op).kernel(op, self, xs, layer, name)
        except KernelRefused as e:
            out = e
        self.values[(op.output.name, layer)] = out
        self.ran.append((op, layer, block))


    def backward(self, seeds: dict) -> dict[str, list]:
        """Every op's `kernel_backward` in reverse from the gradients' laws ``seeds`` ((tensor, layer) -> `Law`), a
        refusal propagating to everything upstream of its input slot; parameters' gradient factors land in ``records``
        (returned). A parameter is refused only where its own factors were not formed: its use's gradient or inputs
        refused, or its op refusing before recording them (one refusing after refuses its input only). Each backward
        is its own: the families and merges it adds are dropped after it, so a later one starts from the forward's
        (two backwards' images are never read jointly)."""
        self.records = {}
        families, merges = dict(self.families), len(self._merges)
        grads: dict[tuple, Law | KernelRefused] = dict(seeds)
        for op, layer, block in reversed(self.ran):
            g = grads.pop((op.output.name, layer), None)
            if g is None:
                continue
            keys = [self.limit._key(x, layer, block) for x in op.inputs]
            xs = [self.values[k] for k in keys]
            refused = g if isinstance(g, KernelRefused) else next((x for x in xs if isinstance(x, KernelRefused)), None)
            uses = len(self.records.get(op.param.name, ())) if op.param is not None else 0
            try:
                back = [refused] * len(xs) if refused else of(op).kernel_backward(op, self, xs, g, layer)
            except KernelRefused as e:
                back, refused = [e] * len(xs), e
            if op.param is not None and refused and len(self.records.get(op.param.name, ())) == uses:
                self.record(op, layer, refused)
            for k, gx in zip(keys, back):
                have = grads.get(k)
                if gx is None or isinstance(have, KernelRefused):
                    continue
                grads[k] = gx if have is None or isinstance(gx, KernelRefused) else have + gx
        self.families = families
        del self._merges[merges:]
        return self.records

