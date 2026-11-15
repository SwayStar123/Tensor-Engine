"""The exact first-order gain a_h of each stepped group's first step at init in the Tensor Programs width limit, no
sampling (`docs/research/cross_arch_conversion.md` §2, *Exact a_h*): the estimand of `kappa.first_steps`' a, read off
the first forward and backward by the kernel recursion.

Rows: the joint step + held-out batch's (sequence, position) pairs times a tensor's fixed axes. A tensor on a growing
axis is a `Law` over that axis's i.i.d. coordinates: terms c(row) prod_k f_k(G_k(row)), each G_k a linear combination
of jointly Gaussian leaves (`Family`: one per matrix and direction, over the rows of all its uses), at one leading
exponent in r whose coefficient alone is kept. A fixed tensor is a deterministic array (the logits at r^0). Each op's
map is its primitive's `kernel` / `kernel_backward`, each transform's gain its `LimitRule.kernel_gain`. Expectations
split their Gaussian arguments into independent blocks by family: identity factors by Isserlis, at most two arguments
by the trapezoid rule (`expectation`), else refused. Every array carries a bound on its numerical error (`Num`): each
integral's own bound, and its inputs' propagated to first order (Price's theorem; `KERNEL_FIRST_ORDER_ERROR`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from fractions import Fraction
from typing import Callable

import numpy as np
import torch

from .. import torch_ops
from ..activations import ACTIVATIONS
from ..assumptions import KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR, DataLaw, Stated
from ..errors import DerivationError, KernelRefused
from ..graph import Dim
from ..parameterization import Status
from ..sde import Undetermined
from ..torch_optim import DEFAULT_EPS
from ..primitives import of
from . import expectation
from .kappa import REPLICAS, _NO_GRADIENT, _class_constant, _uniform_targets, probe, unrun
from .program import LimitModel
from .reference import _where

TOL = 1e-10         # each trapezoid integral's error tolerance (relative to its envelope's mean)
CHUNK = 64          # covariances per trapezoid call (its grid's memory)


@dataclass(frozen=True)
class ExactGain:
    """A group's exact a: the mean over replica draws of ``per_replica`` (each exact for its batches), ``error`` a bound
    on ``a``'s numerical error (first order: `KERNEL_FIRST_ORDER_ERROR`), ``stated`` what it rests on."""
    a: float
    per_replica: tuple[float, ...]
    error: float
    stated: tuple[Stated, ...]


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

class Family:
    """Jointly Gaussian leaves along one growing dim's coordinates, independent of every other family, ``cov`` over its
    rows (coefficients); another use of its matrix appends rows (`extend`)."""

    def __init__(self):
        self.cov = Num.of(np.zeros((0, 0)))
        self.sources: list = []         # what each block of rows is the image of, for the next block's cross terms

    def extend(self, block: Num, cross: Num) -> np.ndarray:
        """Append rows with covariance ``block`` and ``cross`` (new rows x old rows); their indices."""
        old = self.cov.v.shape[0]
        top = Num(np.concatenate((self.cov.v, cross.v.T), 1), np.concatenate((self.cov.e, cross.e.T), 1))
        bottom = Num(np.concatenate((cross.v, block.v), 1), np.concatenate((cross.e, block.e), 1))
        self.cov = Num(np.concatenate((top.v, bottom.v)), np.concatenate((top.e, bottom.e)))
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
        """Cov(self(i), o(j)) over rows (``diagonal``: i = j only)."""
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
    exactly zero) and the terms of that order's coefficient."""
    axes: tuple
    sizes: tuple
    grow: Dim | None
    exp: Fraction | None
    terms: tuple = ()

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
                   tuple(Term(t.coef * c, t.factors) for t in self.terms))

    def times(self, c: Num, exp: Fraction) -> Law:
        """Times a deterministic per-row coefficient ``c`` at ``exp`` (exactly zero terms dropped)."""
        terms = tuple(u for u in (Term(t.coef * c, t.factors) for t in self.terms) if u.coef.v.any() or u.coef.e.any())
        if self.exp is None or not terms:
            return self.zero()
        return Law(self.axes, self.sizes, self.grow, self.exp + exp, terms)

    def __add__(self, o: Law) -> Law:
        if self.axes != o.axes:
            raise KernelRefused(f"a sum of tensors on axes {self.axes} and {o.axes}")
        grow = self.grow if self.grow is not None else o.grow
        if o.exp is None or self.exp is not None and self.exp > o.exp:
            return Law(self.axes, self.sizes, grow, self.exp, self.terms)
        if self.exp is None or o.exp > self.exp:
            return Law(o.axes, o.sizes, grow, o.exp, o.terms)
        return Law(self.axes, self.sizes, grow, self.exp, self.terms + o.terms)

    def __mul__(self, o: Law) -> Law:
        if self.axes != o.axes:
            raise KernelRefused(f"a product of tensors on axes {self.axes} and {o.axes}")
        grow = self.grow if self.grow is not None else o.grow
        if self.exp is None or o.exp is None:
            return Law(self.axes, self.sizes, grow, None)
        return Law(self.axes, self.sizes, grow, self.exp + o.exp,
                   tuple(Term(a.coef * b.coef, a.factors + b.factors) for a in self.terms for b in o.terms))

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
        return Law(self.axes, self.sizes, self.grow, Fraction(0), (Term(Num.of(np.ones(self.rows)), ((fn, g),)),))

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

    def ones(self) -> Law:
        """The constant 1 on this law's rows and particle."""
        return Law(self.axes, self.sizes, self.grow, Fraction(0), (Term(Num.of(np.ones(self.rows))),))

    @property
    def constant_terms(self) -> bool:
        return all(not t.factors for t in self.terms)

    def gather(self, index: np.ndarray, axes: tuple, sizes: tuple, grow) -> Law:
        """Row ``index[i]`` at row i of a tensor on ``axes``."""
        return Law(tuple(axes), tuple(sizes), grow, self.exp, tuple(t.gather(index) for t in self.terms))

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
        return Law(("use", *first.axes), (len(laws), *first.sizes), first.grow, top, tuple(terms))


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


def _trapezoid(fns: list[Fn], cov: Num) -> Num:
    """E[prod_k fns[k](X_k)], X ~ N(0, cov) (k <= 2), with the quadrature's bound and the covariance's error to first
    order: by Price, d/dC_pq = E[d_p d_q F] (1/2 E[d_p^2 F] on the diagonal), bounded by its factors' envelopes."""
    value, error = _quadrature(fns, cov.v)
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


def _quadrature(fns: list[Fn], cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`expectation.trapezoid` over a batch of covariances, each distinct one once, in chunks of `CHUNK`."""
    k = cov.shape[-1]
    flat = cov.reshape(-1, k * k)
    if k == 2 and fns[0].key == fns[1].key:     # one function twice: the arguments' order is free
        swap = flat[:, 0] > flat[:, 3]
        flat = np.where(swap[:, None], flat[:, [3, 2, 1, 0]], flat)
    unique, inverse = np.unique(flat, axis=0, return_inverse=True)
    value, error = np.empty(len(unique)), np.empty(len(unique))
    for start in range(0, len(unique), CHUNK):
        part = unique[start:start + CHUNK].reshape(-1, k, k)
        value[start:start + CHUNK], error[start:start + CHUNK] = expectation.trapezoid(
            [(f, f.strip) for f in fns], part, TOL)
    shape = cov.shape[:-2]
    return value[inverse.reshape(-1)].reshape(shape), error[inverse.reshape(-1)].reshape(shape)


class Kernel:
    """One replica's init forward and backward by the kernel recursion, on a `LimitModel`'s conventions (its hyper,
    init scales, factors, layout, blocks; its forward is not run). ``batches``: the step and held-out probe batches
    (`kappa.probe`), run as one."""

    def __init__(self, limit: LimitModel, batches):
        self.limit = limit
        (tokens, targets, inputs), held = [torch.cat(pair) for pair in zip(batches[0][:2], batches[1][:2])] + [
            {name: torch.cat((x, batches[1][2][name])) for name, x in batches[0][2].items()}], batches[0][0].shape[0]
        self.tokens, self.targets, self.inputs, self.held = tokens, targets, inputs, held
        self.batch, self.positions = tokens.shape
        self.families: dict[tuple, Family] = {}
        self._splits: dict = {}                   # `split`'s family copies and arguments
        self.records: dict[str, list] = {}       # parameter -> per use: its gradient factors, or why refused
        self.values: dict[tuple, Law | KernelRefused] = {}
        self.ran: list = []                       # (op, layer, block) in forward order
        self._forward()

    # ----- conventions ------------------------------------------------------------------------------------------------
    def size(self, axis) -> int:
        if axis == "B":
            return self.batch
        if axis == "P":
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
            cov = self._block_cov([args[i] for i in block], diagonal, shape)
            if all(f is IDENTITY for i in block for f in fns[i]):
                mean = _isserlis(cov, [len(fns[i]) for i in block])
            elif len(block) <= 2:
                where = f"an expectation over {len(block)} jointly Gaussian arguments"
                mean = _trapezoid([_product(fns[i], where) for i in block], cov)
            else:
                raise KernelRefused(f"an expectation over a block of {len(block)} jointly Gaussian arguments with a "
                                    "nonlinear factor: no bounded quadrature beyond dimension 2")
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
        pair = self.expect(a, b)
        fixed = [x for x in over if x != particle]
        ia, ib = [a.row_axes.index(x) for x in fixed], [b.row_axes.index(x) for x in fixed]
        keep_a = [i for i in range(len(a.sizes)) if i not in ia]
        keep_b = [i for i in range(len(b.sizes)) if i not in ib]

        def contract(m):
            m = m.reshape(*a.sizes, *b.sizes)
            letters = "abcdefghijklmnopqrstuvwxyz"
            sa = [letters[i] for i in range(len(a.sizes))]
            sb = [letters[len(a.sizes) + i] for i in range(len(b.sizes))]
            for i, j in zip(ia, ib):
                sb[j] = sa[i]
            out = "".join(sa[i] for i in keep_a) + "".join(sb[i] for i in keep_b)
            m = np.einsum(f"{''.join(sa)}{''.join(sb)}->{out}", m)
            return m.reshape(math.prod(a.sizes[i] for i in keep_a), math.prod(b.sizes[i] for i in keep_b))
        g = pair.map(contract)
        exp = a.exp + b.exp
        if particle is not None:
            g, exp = g * self.limit.layout.base[particle.name], exp + 1
        return g, exp

    # ----- what a primitive's `kernel` uses --------------------------------------------------------------------------
    def image(self, key: tuple, dim: Dim, x: Law, over: tuple, variance: float, exp: Fraction, axes: tuple) -> Law:
        """The image of ``x`` under a Gaussian matrix (entry variance ``variance`` r^(2 ``exp``)) contracted over its
        ``over`` axes: family ``key`` (its new coordinates along ``dim``) extended by these rows, jointly Gaussian with
        its earlier images; a tensor on ``axes``."""
        if x.exp is None or variance == 0:
            return self.zero(axes)
        family = self.families.setdefault(key, Family())
        block, e = self.gram(x, x, over)
        crosses = []
        for source, e_source in family.sources:
            if e_source != e:
                raise KernelRefused(f"{key[0]}: its uses' inputs are of different orders r^{e_source}, r^{e}: one "
                                    "family's leaves are normalised at one order")
            crosses.append(self.gram(x, source, over)[0])
        cross = Num(np.concatenate([c.v for c in crosses], 1), np.concatenate([c.e for c in crosses], 1)) \
            if crosses else Num.of(np.zeros((block.v.shape[0], 0)))
        columns = family.extend(block * variance, cross * variance)
        family.sources.append((x, e))
        grow, sizes = self.shaped(axes)
        if grow != dim or [a for a in axes if a != grow] != [a for a in x.row_axes if a not in over]:
            raise ValueError(f"{key[0]}: an image of rows {x.row_axes} less {over} onto {axes}")
        return Law(tuple(axes), sizes, dim, exp + e / 2, (Term(Num.of(np.ones(len(columns))),
                                                           ((IDENTITY, Gauss.leaf(family, columns)),)),))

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
            family = self.families.setdefault(("init", key), Family())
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

    def reduce(self, law: Law, axes: tuple) -> Law:
        """``law`` summed over the axes not in ``axes`` (onto their order): fixed ones exactly, the growing one n E."""
        axes = tuple(axes)
        if law.axes == axes or law.exp is None:
            return law if law.axes == axes else self.zero(axes)
        if law.grow is not None and law.grow not in axes:
            mean = self.expect(law, law.ones(), diagonal=True) * self.limit.layout.base[law.grow.name]
            law = Law(law.row_axes, law.sizes, None, law.exp + 1, (Term(mean),))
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

    def split(self, law: Law, axes: tuple, copies: int) -> Law:
        """``law`` with its growing axis split into a growing one and a fixed one of ``copies`` entries (a reshape
        [n] -> [n / copies, copies]; the result on ``axes``): a new coordinate carries ``copies`` independent
        coordinates of the old law, each family copied once per entry (covariance kron(I, cov))."""
        grow, sizes = self.shaped(axes)
        rows = [a for a in axes if a != grow]
        new = next(a for a in rows if a not in law.row_axes)
        if law.grow is None or grow is None or sorted(map(str, rows)) != sorted(map(str, (*law.row_axes, new))) \
                or self.size(new) != copies:
            raise ValueError(f"a split of {law.axes} onto {axes}")
        grid = np.indices(sizes).reshape(len(sizes), -1)
        old = np.ravel_multi_index([grid[rows.index(a)] for a in law.row_axes], law.sizes)
        k = grid[rows.index(new)]
        terms = tuple(Term(t.coef.map(lambda c: c[old]), tuple((f, self._copied(g, old, k, copies)) for f, g in
                                                               t.factors)) for t in law.terms)
        return Law(tuple(axes), sizes, grow, law.exp, terms)

    def _copied(self, g: Gauss, old: np.ndarray, k: np.ndarray, copies: int) -> Gauss:
        """g's row old[i] read in copy k[i] of its families (memoised: one family and one argument per split)."""
        key = (id(g), old.tobytes(), k.tobytes())
        if key not in self._splits:
            parts = {}
            for f, a in g.parts.items():
                family = self._splits.setdefault((id(f), copies), Family())
                if not family.cov.v.size:
                    eye = np.eye(copies)
                    family.extend(Num(np.kron(eye, f.cov.v), np.kron(eye, f.cov.e)),
                                  Num.of(np.zeros((copies * f.cov.v.shape[0], 0))))
                width = f.cov.v.shape[0]
                v, e = (np.zeros((len(old), copies * width)) for _ in range(2))
                for i, (r, c) in enumerate(zip(old, k)):
                    v[i, c * width:c * width + a.v.shape[1]] = a.v[r]
                    e[i, c * width:c * width + a.v.shape[1]] = a.e[r]
                parts[family] = Num(v, e)
            self._splits[key] = Gauss(parts)
        return self._splits[key]

    def record(self, op, layer: int, factors: list[tuple[Law, tuple]]) -> None:
        """A use's gradient of its parameter per entry: summed over rows, the product of independent ``factors`` (a
        `Law` and the parameter axes it carries)."""
        self.records.setdefault(op.param.name, []).append(factors)

    # ----- the passes ------------------------------------------------------------------------------------------------
    def _forward(self) -> None:
        limit = self.limit
        for t in limit.graph.tensors.values():
            if t.producer is not None:
                continue
            x = self.inputs[t.name] if t.name in self.inputs else torch_ops.ENCODINGS[t.encoding].build(
                self.tokens, limit.layout.base[t.dims[0].name])
            self.values[(t.name, 0)] = Law.constant(x.double().numpy(), self.axes(t))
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

    def logits(self) -> tuple[Law, np.ndarray]:
        """The loss input's law and its r^0 coefficients (refused: random, growing, or not read per position)."""
        if len(self.limit.graph.loss_inputs) != 1:
            raise KernelRefused(f"{len(self.limit.graph.loss_inputs)} loss inputs")
        (t,) = self.limit.graph.loss_inputs
        law = self.values[(t.name, self.limit._final_layer(t))]
        if isinstance(law, KernelRefused):
            raise law
        if law.axes != ("B", "P", *t.dims) or len(t.dims) != 1:
            raise KernelRefused(f"loss input {t.name} has the layout {law.axes}: its loss is not read in the limit")
        if law.exp is not None and law.exp > 0:
            raise KernelRefused(f"the logits {t.name} grow like r^{law.exp}")
        if law.exp == 0 and not law.constant_terms:
            raise KernelRefused(f"the logits {t.name} are random at r^0 (an integral over the vocabulary's law)")
        return law, np.zeros(law.sizes) if law.exp is None or law.exp < 0 else law.values().v

    def backward(self, logits: Law, f0: np.ndarray) -> None:
        """Seed the loss's gradient at the r^0 logits (each batch's mean cross-entropy over its rows) and run every op's
        `kernel_backward` in reverse, a refusal propagating to everything its gradient reaches."""
        p = torch.softmax(torch.from_numpy(f0), -1).numpy()
        y = np.eye(p.shape[-1])[self.targets.numpy()]
        seed = (p - y) / (self.held * self.positions)
        t = self.limit.graph.loss_inputs[0]
        grads: dict[tuple, Law | KernelRefused] = {(t.name, self.limit._final_layer(t)):
                                                   Law.constant(seed, logits.axes)}
        for op, layer, block in reversed(self.ran):
            g = grads.pop((op.output.name, layer), None)
            if g is None:
                continue
            keys = [self.limit._key(x, layer, block) for x in op.inputs]
            xs = [self.values[k] for k in keys]
            refused = g if isinstance(g, KernelRefused) else next((x for x in xs if isinstance(x, KernelRefused)), None)
            try:
                back = [refused] * len(xs) if refused else of(op).kernel_backward(op, self, xs, g, layer)
            except KernelRefused as e:
                back = [e] * len(xs)
            if op.param is not None and isinstance(back[0], KernelRefused):
                self.records.setdefault(op.param.name, []).append(back[0])
            for k, gx in zip(keys, back):
                have = grads.get(k)
                if gx is None or isinstance(have, KernelRefused):
                    continue
                grads[k] = gx if have is None or isinstance(gx, KernelRefused) else have + gx

    # ----- the gain ---------------------------------------------------------------------------------------------------
    def gain(self, name: str) -> Num:
        """Group ``name``'s a at r^0 (its transform's `LimitRule.kernel_gain`); refused where the gradient or the rule
        is undetermined, or where the step does not move the logits at leading order."""
        uses = self.records.get(name, [])
        why = next((u for u in uses if isinstance(u, KernelRefused)), None)
        if why is not None:
            raise KernelRefused(f"its gradient flows back through what the kernel refuses: {why}")
        h = self.limit.hyper[name]
        value, exp = (None, None) if not uses else h.transform.limit_rule().kernel_gain(Gradient.of(self, uses), h)
        if exp is None or exp < 0:
            raise KernelRefused("its first step does not move the logits at leading order (a -> 0 in the limit)")
        if exp > 0:
            raise KernelRefused(f"its first step moves the logits like r^{exp}: the logits grow")
        return value


@dataclass
class Gradient:
    """A group's gradient at init per parameter entry: summed over rows (every use's, stacked), the product of its
    independent ``factors`` (a `Law` and the parameter axes it carries); ``held`` / ``step`` mark each batch's rows."""
    kernel: Kernel
    factors: list
    held: np.ndarray
    step: np.ndarray

    @staticmethod
    def of(kernel: Kernel, uses: list) -> Gradient:
        """Every use's factors stacked; the uses below the leading order of the product dropped (refused where two
        leading uses split their order differently between factors)."""
        orders = [sum(f.exp for f, _ in u) if all(f.exp is not None for f, _ in u) else None for u in uses]
        top = max((o for o in orders if o is not None), default=None)
        live = [u for u, o in zip(uses, orders) if o is not None and o == top]
        if not live:
            return Gradient(kernel, [], np.zeros(0, bool), np.zeros(0, bool))
        if len({tuple(f.exp for f, _ in u) for u in live}) > 1:
            raise KernelRefused("its uses split the gradient's leading order differently between its factors")
        factors = [(Law.stack([u[k][0] for u in live]), live[0][k][1]) for k in range(len(live[0]))]
        law, over = factors[0]
        rows = [a for a in law.row_axes if a not in over]
        if any([a for a in f.row_axes if a not in o] != rows for f, o in factors):
            raise ValueError(f"gradient factors on different rows {[f.row_axes for f, _ in factors]}")
        sizes = [s for a, s in zip(law.row_axes, law.sizes) if a not in over]
        batch = np.indices(sizes)[rows.index("B")].reshape(-1)
        return Gradient(kernel, factors, batch >= kernel.held, batch < kernel.held)

    def gram(self, k: int) -> tuple[Num, Fraction]:
        """Factor k's (coefficient, exponent) of sum over its entries of f(r) f(r') over row pairs."""
        law, over = self.factors[k]
        return self.kernel.gram(law, law, over)

    def pairs(self, m: Num) -> Num:
        """The sum of ``m`` over held-out x step row pairs."""
        return m.map(lambda x: x[np.ix_(self.held, self.step)].sum())

    def entries(self, k: int) -> tuple[Num, float, int]:
        """A deterministic factor's values (rows x fixed entries), and its growing entry axis's (base, power)."""
        law, over = self.factors[k]
        values = law.values()
        rows = [a for a in law.row_axes if a not in over]
        fixed = [a for a in law.row_axes if a in over]
        order = [law.row_axes.index(a) for a in rows + fixed]
        r = math.prod(law.sizes[law.row_axes.index(a)] for a in rows)
        flat = values.map(lambda v: v.transpose(order).reshape(r, -1))
        base = self.kernel.limit.layout.base[law.grow.name] if law.grow is not None else 1.0
        return flat, base, int(law.grow is not None)

    def cov(self, k: int) -> tuple[Num, float]:
        """A Gaussian factor's covariance over rows and its particle's base size; refused unless it carries exactly its
        particle."""
        law, over = self.factors[k]
        if tuple(over) != (law.grow,):
            raise KernelRefused(f"a Gaussian gradient factor carrying the parameter axes {over}, not its particle "
                                "alone")
        g = law.gaussian
        return g.cov(g), self.kernel.limit.layout.base[law.grow.name]

    def kind(self, k: int) -> str | None:
        """"constant", "gaussian" or None (neither)."""
        law, _ = self.factors[k]
        return "constant" if law.constant_terms else "gaussian" if law.gaussian is not None else None

    def exp(self, k: int) -> Fraction:
        return self.factors[k][0].exp

    @property
    def dimension(self) -> int:
        """The rows the gradient sums over: the dimension of its per-entry law."""
        return int(self.held.sum() + self.step.sum())


# ----- the entry point ------------------------------------------------------------------------------------------------

def _reason(e: Exception) -> str:
    """A refusal's reason; another failure's with where it was raised."""
    return str(e) if isinstance(e, KernelRefused) else f"the kernel refuses ({type(e).__name__} at {_where(e)}): {e}"


def first_order_gains(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                      replicas: int = REPLICAS, seed: int = 0, groups=None) -> dict[str, ExactGain | Undetermined]:
    """Every stepped group's (of ``groups``, default all) exact a of a `torch_model.GraphModel` rendered for
    ``optimizer``, over the replica draws of `kappa.first_steps` (seeds ``seed`` onwards, its probe batches), or why it
    is undetermined."""
    if replicas < 1:
        raise ValueError("at least one replica")
    probe(model.graph, model.shape.base, batch, seq_len, data, torch.Generator())   # its laws fit
    groups = [name for name, rule in model.rules.items()
              if rule.status is Status.STEPPED and (groups is None or name in groups)]
    why = unrun(model)
    if why:
        return {h: Undetermined(f"the limit does not run this model: {why}") for h in groups}
    limit = LimitModel(model.graph, model.derivation, model.rules, optimizer, dict(model.shape.base),
                       dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS,
                       betas=betas, virtual=1, sample=1, seed=seed)
    gains: dict[str, list] = {h: [] for h in groups}
    refused: dict[str, str] = {}
    for r in range(seed, seed + replicas):
        gen = torch.Generator().manual_seed(r)
        batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
        try:
            kernel = Kernel(limit, batches)
            logits, f0 = kernel.logits()
            if _uniform_targets(data) and _class_constant([torch.from_numpy(f0[kernel.held:])]):
                raise KernelRefused(_NO_GRADIENT)
            kernel.backward(logits, f0)
        except (NotImplementedError, ValueError, DerivationError) as e:      # every group's
            refused.update({h: _reason(e) for h in groups if h not in refused})
            break
        for h in groups:
            if h in refused:
                continue
            try:
                gains[h].append(kernel.gain(h))
            except (NotImplementedError, ValueError, DerivationError) as e:
                refused[h] = _reason(e)
    found = {}
    for h in groups:
        if h in refused:
            found[h] = Undetermined(refused[h])
            continue
        values = [float(v.v) for v in gains[h]]
        found[h] = ExactGain(float(np.mean(values)), tuple(values), float(np.mean([float(v.e) for v in gains[h]])),
                             (KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR))
    return found
