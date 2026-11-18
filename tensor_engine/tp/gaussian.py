"""A fixed Gaussian matrix in the infinite-width limit: NETSOR-transpose's Master Theorem.

W-hat (n_out x n_in, entries N(0, 1/n_in)) is never materialised. Every product with it is a new
per-coordinate random variable Z = Z-hat + Z-dot (Yang, Tensor Programs II/III):

* Z-hat^{W x}: Gaussian, jointly with every earlier Z-hat^{W x'} with covariance E[x x'] (moments over
  the input space). Sampled conditionally on the earlier ones (Gaussian conditioning).
* Z-dot^{W x} = sum over earlier W^T y of Z^y E[dZ^x / dZ-hat^{W^T y}]: the correction for x having
  been computed from W^T. The expected derivative is read off by Stein's lemma, a regression of x on
  the Z-hat^{W^T y} (exact for a Gaussian family).

and symmetrically for W^T (its entries are N(0, rho / n_out), rho = n_out / n_in, which puts rho into
its covariance and its correction).

Variance reduction: the regression for Z-dot also uses, as control variates, the vectors this matrix
was applied to before the first product with its transpose. They were computed before any
Z-hat^{W^T y} existed, so they are independent of them: including them leaves the expected
derivatives unchanged but removes the (often dominant) part of x they explain, e.g. x_t = x_0 + small
change. The two families (W and W^T products) are independent of each
other and of every other matrix.

Cost (`_Basis`): both the conditioning and the regression only depend on the span of what they condition on, so each
family keeps a basis of the vectors applied so far (each new block of columns contributes the directions its residual
has; a block that lies in the span adds nothing) with the Cholesky factor of its Gram matrix, grown by bordering. A
product then costs O(n s m) for a basis of s <= n directions instead of re-factoring every earlier column, which is what
makes long training runs (hundreds of steps, a basis that saturates at the virtual width) affordable. A direction is kept
when its residual eigenvalue (in units of the columns, which are normalised to unit RMS) exceeds ``tol``; one that is not
contributes a Gaussian part of standard deviation at most sqrt(rho tol) per unit input RMS that the sample leaves out:
the stated error of the truncation (``tol`` = `PINV_RTOL` by default, the round-off level).

Arrays are (coordinates, columns): coordinates are the particles of a space (a virtual width), columns
the vectors applied at once (batch x positions).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from ..provenance import source, without_own, zdot_parity
from .series import Families, Parity, odd_product, par_merge, par_mul

PINV_RTOL = 1e-9


@dataclass(frozen=True)
class Draws:
    """Random arrays over some axes, drawn at the ``top`` sizes (the drawn width's) and cut to the run's ``sizes``
    along each axis (`tape.Layout.draws`): runs at several virtual widths below one drawn width read one draw, nested
    (each run's draws exact in law: a block of i.i.d. entries, or the drawn order of its own particles)."""
    sizes: tuple[int, ...]
    top: tuple[int, ...]

    @classmethod
    def flat(cls, n: int) -> "Draws":
        """Over ``n`` particles, unnested."""
        return cls((n,), (n,))

    def leading(self, draw) -> torch.Tensor:
        """``draw(top)`` cut to ``sizes``."""
        return draw(self.top)[tuple(slice(0, s) for s in self.sizes)]

    def normal(self, columns: int, gen: torch.Generator, dtype) -> torch.Tensor:
        """(particles, columns) standard normals, the particles flattened."""
        nested = Draws((*self.sizes, columns), (*self.top, columns))
        return nested.leading(lambda shape: torch.randn(shape, generator=gen, dtype=dtype)).reshape(-1, columns)

    def permutation(self, gen: torch.Generator) -> torch.Tensor:
        """A uniformly random order of the flattened particles: the drawn width's order, its other particles dropped."""
        index = torch.unravel_index(torch.randperm(math.prod(self.top), generator=gen), self.top)
        kept = torch.stack([i < s for i, s in zip(index, self.sizes)]).all(0)
        flat = torch.zeros_like(index[0])
        for i, s in zip(index, self.sizes):
            flat = flat * s + i
        return flat[kept]


@dataclass(frozen=True)
class RawMomentSEM:
    """Pre-whitening cross-product means and, for IID coordinates, their Monte Carlo standard errors."""

    direction: str
    application: int
    regression_terms: torch.Tensor
    estimates: torch.Tensor
    standard_errors: torch.Tensor | None


def sqrt_psd(g: torch.Tensor, tol: float = 0.0) -> torch.Tensor:
    w, v = torch.linalg.eigh((g + g.T) / 2)
    return (v * torch.where(w > tol, w.sqrt(), torch.zeros_like(w))) @ v.T


def _residual_tolerance(x: torch.Tensor, tol: float) -> float:
    return tol * max(float(torch.diagonal(x.T @ x).max()) / x.shape[0], 1e-300)


class _Growing:
    """A (rows x s) array grown by appending columns, with capacity doubling (appends cost O(new columns), not O(s))."""

    def __init__(self, rows: int, dtype):
        self.data = torch.zeros(rows, 16, dtype=dtype)
        self.size = 0

    def append(self, cols: torch.Tensor) -> None:
        k = cols.shape[1]
        if self.size + k > self.data.shape[1]:
            grown = torch.zeros(self.data.shape[0], max(2 * self.data.shape[1], self.size + k), dtype=self.data.dtype)
            grown[:, :self.size] = self.data[:, :self.size]
            self.data = grown
        self.data[:, self.size:self.size + k] = cols
        self.size += k

    @property
    def value(self) -> torch.Tensor:
        return self.data[:, :self.size]


class _Basis:
    """Columns (n x s) and the lower Cholesky factor L of their Gram matrix (moments over the n coordinates). Each column
    carries a parity (an index into ``parities``; None: never odd): with ``zero_odd``, the moments between columns whose
    product is odd under a source are exactly zero, as their limits are. Grown by bordering: a new block of columns X adds the
    directions X U_k of the eigenvectors of its Schur complement (its residual Gram matrix after the basis) whose eigenvalues
    exceed the tolerance, so the basis spans every column added so far, up to the tolerance, with s <= n."""

    def __init__(self, n: int, dtype, zero_odd: bool, along=None):
        self.along = along or (lambda parity: parity)     # the parity's sources that vary along the n coordinates
        self.cols = _Growing(n, dtype)
        self.L = torch.zeros(0, 0, dtype=dtype)
        self.parities: list = []                    # distinct parities (`Parity`, or None)
        self.parity_of = torch.zeros(0, dtype=torch.long)     # per column: index into parities
        self.zero_odd = zero_odd
        self._masks: dict = {}

    @property
    def size(self) -> int:
        return self.cols.size

    def _parity_index(self, parity) -> int:
        # raw: `odd` applies `along` to the product, so a source and its view fold first
        parity = None if parity is None else Parity.of(parity)
        for i, p in enumerate(self.parities):
            if p == parity:
                return i
        self.parities.append(parity)
        self._masks = {}
        return len(self.parities) - 1

    def odd(self, parity: dict) -> torch.Tensor:
        """The columns whose product with a vector of ``parity`` is odd under a source (boolean, one per column)."""
        parity = Parity.of(parity)
        table = self._masks.get(parity)
        if table is None:
            table = torch.tensor([p is not None and odd_product(self.along(par_mul(p, parity)), {})
                                  for p in self.parities], dtype=torch.bool)
            self._masks[parity] = table
        return table[self.parity_of] if len(self.parities) else torch.zeros(0, dtype=torch.bool)

    def gram_with(self, x: torch.Tensor, parity: dict) -> torch.Tensor:
        """The moments of the basis with x (s x m)."""
        g = self.cols.value.T @ x / x.shape[0]
        if self.zero_odd and self.size:
            g[self.odd(parity)] = 0
        return g

    def whiten(self, g: torch.Tensor) -> torch.Tensor:
        """L^-1 g."""
        if self.size == 0:
            return g
        return torch.linalg.solve_triangular(self.L, g, upper=False)

    def coefficients(self, a: torch.Tensor) -> torch.Tensor:
        """L^-T a: with a = L^-1 g, the regression coefficients G^-1 g."""
        if self.size == 0:
            return a
        return torch.linalg.solve_triangular(self.L.T, a, upper=True)

    def extend(self, x: torch.Tensor, parity, a: torch.Tensor, residual: torch.Tensor, tol: float) -> torch.Tensor:
        """Add the directions of the columns x (n x m; a = L^-1 G(basis, x), ``residual`` their Schur complement) whose
        residual eigenvalue exceeds ``tol`` times the largest diagonal moment of x. Returns U_k (m x k), the combinations
        of x's columns added (k may be 0)."""
        w, v = torch.linalg.eigh((residual + residual.T) / 2)
        keep = w > _residual_tolerance(x, tol)
        room = self.cols.data.shape[0] - self.size            # a basis of n-dim vectors has at most n directions
        if int(keep.sum()) > room:                            # (the zeroed odd moments can leave spurious residuals)
            keep = keep & (w >= torch.sort(w, descending=True).values[max(room, 1) - 1]) if room > 0 else keep & False
        if not bool(keep.any()):
            return v[:, :0]
        u = v[:, keep]
        s, k = self.size, u.shape[1]
        L = torch.zeros(s + k, s + k, dtype=self.L.dtype)
        L[:s, :s] = self.L
        L[s:, :s] = u.T @ a.T
        L[s:, s:] = torch.diag(w[keep].sqrt())
        self.L = L
        self.cols.append(x @ u)
        self.parity_of = torch.cat([self.parity_of, torch.full((k,), self._parity_index(parity), dtype=torch.long)])
        return u


class _Family:
    """The products with one of W, W^T: the basis of its inputs with their Gaussian parts (``leaves``: the same combinations
    of the leaves; ``blocks``: per apply that added directions, (first column, columns, input parity, leaf parity)), the
    count of controls (basis directions recorded before the other family's first product), the regression basis of its
    Z-dot (controls, then the other family's leaves) with ``fed`` the matching combinations of the other family's inputs
    and their dependencies (zero and empty for controls), ``pair_of`` per regression column the index of its (input
    parity, leaf parity) in ``pairs`` (-1: a control)."""

    def __init__(self, n_in: int, n_out: int, dtype, along=None):
        self.along = along
        self.basis = _Basis(n_in, dtype, zero_odd=True, along=along)
        self.leaves = _Growing(n_out, dtype)
        self.blocks: list[tuple] = []
        self.controls = 0
        self.regression: _Basis | None = None
        self.fed: _Growing | None = None
        self.fed_dependencies: list[Families] = []
        self.pairs: list[tuple] = []
        self.pair_of = torch.zeros(0, dtype=torch.long)
        self.included = 0                           # other family's blocks in the regression basis
        self.repeat_controls: list[tuple] = []      # pre-opposite repeats; each added a bounded basis direction
        self.count = 0

    def __bool__(self) -> bool:
        return self.count > 0


class Parts(NamedTuple):
    """W-hat x as its Gaussian part Z-hat and its Z-dot part (None where zero), each (array, parity, dependencies)."""
    hat: tuple[torch.Tensor, Parity, Families]
    dot: tuple[torch.Tensor, Parity, Families] | None

    def total(self) -> tuple[torch.Tensor, Parity]:
        """The sum of the parts and its (conservative) parity."""
        z, par, _ = self.hat
        if self.dot is None:
            return z, par
        return z + self.dot[0], par_merge(par, self.dot[1])


class GaussianMatrix:
    def __init__(self, source: str, c_in: int, c_out: int, rho: float, gen: torch.Generator, dtype=torch.float64,
                 tol: float = PINV_RTOL, along: tuple | None = None, independent_coordinate_samples: bool = False,
                 draws: tuple[Draws, Draws] | None = None):
        """``along``: (restriction to the sources that vary along the input coordinates, the same for the output ones),
        each a map of parities (`tape.Layout.along`): a moment over the coordinates of one side is zero by parity only
        under a source that varies along them. Default: every source does. ``draws``: (input side's, output side's)
        noise draws (default unnested)."""
        self.source, self.c_in, self.c_out, self.rho = source, c_in, c_out, rho
        self.draws = draws or (Draws.flat(c_in), Draws.flat(c_out))
        self.gen, self.dtype, self.tol = gen, dtype, tol
        self.iid_coordinates = independent_coordinate_samples
        self.zdot_raw_moment_standard_errors: list[RawMomentSEM] = []
        along_in, along_out = along or (None, None)
        self.fwd, self.bwd = _Family(c_in, c_out, dtype, along_in), _Family(c_out, c_in, dtype, along_out)

    @property
    def fill(self) -> float:
        """The largest fraction of a side's particles spanned by its conditioning or Z-dot regression basis, both fitted
        in-sample (least squares on s of n directions absorbs s / n of an unrelated input's mean square)."""
        return max(self.side_fill(transpose) for transpose in (False, True))

    def side_fill(self, transpose: bool, bases=("basis", "regression")) -> float:
        """`fill` of the ``bases`` a product with W (or W^T) reads (the conditioning basis, the Z-dot regression's)."""
        family = self.bwd if transpose else self.fwd
        return max((b.size / b.cols.data.shape[0] for b in (getattr(family, k) for k in bases) if b is not None),
                   default=0.0)

    def apply(self, x: torch.Tensor, parity: dict) -> tuple[torch.Tensor, dict]:
        """W-hat x for x (c_in, m) of the given parity: (c_out, m) and its parity (the parts' sum, `parts`)."""
        return self.parts(x, parity).total()

    def apply_t(self, y: torch.Tensor, parity: dict) -> tuple[torch.Tensor, dict]:
        """W-hat^T y for y (c_out, m)."""
        return self.parts(y, parity, transpose=True).total()

    def family(self, transpose: bool) -> tuple[str, bool]:
        return self.source, transpose

    def parts(self, x: torch.Tensor, parity: dict, transpose: bool = False,
              dependencies=None) -> Parts:
        """W-hat x (W-hat^T x) as separate parts, so their parity and order remain distinguishable."""
        if transpose:
            return self._apply(x, parity, self.bwd, self.fwd, var=self.rho, s2=self.rho, out=self.draws[0],
                               independent=dependencies is not None and self.family(False) not in dependencies,
                               direction="transpose", dependencies=dependencies)
        return self._apply(x, parity, self.fwd, self.bwd, var=1.0, s2=1.0, out=self.draws[1],
                           independent=dependencies is not None and self.family(True) not in dependencies,
                           direction="forward", dependencies=dependencies)

    def unknown_parity(self, parity: dict, transpose: bool = False) -> Parity:
        """A parity of W-hat (W-hat^T) applied to an unknown vector of ``parity`` (`series.Floor`): its leaf's merged with
        every Z-dot pair's it could regress on (the other family's blocks)."""
        parity = Parity.of(parity)
        out = par_mul(without_own(parity), source(self.source))
        for _, _, fed, leaf, _ in (self.fwd if transpose else self.bwd).blocks:
            out = par_merge(out, zdot_parity(fed, parity, leaf))
        return out

    def _apply(self, x, parity, same: _Family, other: _Family, var: float, s2: float, out: Draws,
               independent: bool, direction: str, dependencies):
        """W-hat x with every column of x scaled to unit RMS first (W-hat acts linearly on each column, and the Gaussian
        conditioning is invariant to a consistent rescaling of the vectors it sees: a Z-dot term y c has y and c scaling
        inversely), the result scaled back. Orders of a series differ by many powers of ten in coefficient at low orders
        (an expansion in r^-1/2 of a quantity that is huge there), and one such column would otherwise make the Gram
        matrices of the conditioning ill-conditioned."""
        scale = x.pow(2).mean(0).sqrt()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        hat, dot = self._apply_unit(x / scale, parity, same, other, var, s2, out, independent, direction,
                                    dependencies)
        return Parts((hat[0] * scale, *hat[1:]), None if dot is None else (dot[0] * scale, *dot[1:]))

    def _apply_unit(self, x, parity, same: _Family, other: _Family, var: float, s2: float, out: Draws,
                    independent: bool, direction: str, dependencies):
        m = x.shape[1]
        parity = Parity.of(parity)
        # the exact flips of x's sources flip W-hat x too; their own-values flips (key~) do not: W-hat x is a leaf of
        # W's Gaussian family, whose law depends on its inputs only through deterministic Gram entries (provenance.source)
        leaf_par = par_mul(without_own(parity), source(self.source))
        noise = out.normal(m, self.gen, self.dtype)
        basis = same.basis
        a = basis.whiten(basis.gram_with(x, parity))
        residual = x.T @ x / x.shape[0] - a.T @ a
        repeated = next((leaf for previous, previous_parity, leaf in same.repeat_controls
                         if previous.shape == x.shape and previous_parity == parity and torch.equal(previous, x)), None)
        residual_tol = var * _residual_tolerance(x, self.tol)
        z_hat = (same.leaves.value @ basis.coefficients(a) + noise @ sqrt_psd(var * residual, residual_tol)
                 if repeated is None else repeated)
        dependencies = Families.of(dependencies or ())
        family = self.family(direction == "transpose")
        dot = None
        if other and not independent:
            zdot, zdot_par, zdot_dependencies = self._zdot(x, parity, same, other, direction, same.count)
            if zdot is not None:
                dot = (s2 * zdot, zdot_par, dependencies | zdot_dependencies | {family})
        start = basis.size
        added = basis.extend(x, parity, a, residual, self.tol)
        if added.shape[1]:
            same.leaves.append(z_hat @ added)
            same.blocks.append((start, added.shape[1], parity, leaf_par, dependencies))
            if not other:
                same.repeat_controls.append((x, parity, z_hat))
        if not other:
            same.controls = basis.size
        same.count += 1
        return Parts((z_hat, leaf_par, dependencies | {family}), dot)

    def _zdot(self, x, parity, same: _Family, other: _Family, direction: str, application: int):
        """sum_y y E[dx / dZ-hat^{W^T y}] over the other family's inputs y (the regression of x on their Gaussian parts,
        with this family's controls), and its parity; (None, None) where it is zero."""
        reg = self._regression(same, other)
        live = same.pair_of >= 0
        if not bool(live.any()):
            return None, None, Families()
        g = reg.cols.value.T @ x / x.shape[0]
        odd = reg.odd(parity)
        g[odd] = 0                                 # the other family's leaves of odd product with x (controls: never)
        sampled = live & ~odd
        if bool(sampled.any()):
            standard_errors = None
            if self.iid_coordinates and x.shape[0] >= 2:
                products = reg.cols.value[:, sampled, None] * x[:, None, :]
                standard_errors = products.var(0, unbiased=True).sqrt() / x.shape[0] ** 0.5
            self.zdot_raw_moment_standard_errors.append(RawMomentSEM(
                direction, application, sampled.nonzero().flatten(), g[sampled].clone(), standard_errors))
        if not bool(torch.any(g[live] != 0)):
            return None, None, Families()
        c = reg.coefficients(reg.whiten(g))
        c[~live] = 0
        nonzero = torch.any(c != 0, dim=1)
        if not bool(nonzero.any()):
            return None, None, Families()
        out_par = None
        for i in torch.unique(same.pair_of[nonzero & live]).tolist():
            fed, leaf = same.pairs[i]
            par = zdot_parity(fed, parity, leaf)
            out_par = par if out_par is None else par_merge(out_par, par)
        used = torch.any(c != 0, dim=1) & live
        dependencies = Families().union(*(same.fed_dependencies[i] for i in used.nonzero().flatten().tolist()))
        return same.fed.value @ c, out_par, dependencies

    def _regression(self, same: _Family, other: _Family) -> _Basis:
        """The regression basis of ``same``'s Z-dot, brought up to date: its controls first, then the other family's leaves
        block by block, with the matching combinations of the other family's inputs and dependencies (``same.fed``;
        zero and empty for controls)."""
        if same.regression is None:
            reg = _Basis(same.basis.cols.value.shape[0], self.dtype, zero_odd=False, along=same.along)
            same.regression, same.fed = reg, _Growing(other.basis.cols.value.shape[0], self.dtype)
            if same.controls:
                v = same.basis.cols.value[:, :same.controls]
                kept = reg.extend(v, None, v.new_zeros(0, v.shape[1]), v.T @ v / v.shape[0], self.tol)
                same.fed.append(v.new_zeros(same.fed.data.shape[0], kept.shape[1]))
                same.fed_dependencies.extend([Families()] * kept.shape[1])
                same.pair_of = torch.full((kept.shape[1],), -1, dtype=torch.long)
        reg = same.regression
        while same.included < len(other.blocks):
            start, size, in_par, leaf_par, dependencies = other.blocks[same.included]
            u = other.leaves.value[:, start:start + size]
            a = reg.whiten(reg.cols.value.T @ u / u.shape[0])
            kept = reg.extend(u, leaf_par, a, u.T @ u / u.shape[0] - a.T @ a, self.tol)
            k = kept.shape[1]
            if k:
                same.fed.append(other.basis.cols.value[:, start:start + size] @ kept)
                same.fed_dependencies.extend([dependencies] * k)
                pair = next((i for i, p in enumerate(same.pairs) if p == (in_par, leaf_par)), None)
                if pair is None:
                    same.pairs.append((in_par, leaf_par))
                    pair = len(same.pairs) - 1
                same.pair_of = torch.cat([same.pair_of, torch.full((k,), pair, dtype=torch.long)])
            same.included += 1
        return reg
