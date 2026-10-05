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

import torch

from .series import odd_product, par_merge, par_mul, source, without_own, zdot_parity

PINV_RTOL = 1e-9
REPEATS = 8          # earlier applies of a family checked for an exactly repeated input (the same Gaussian part)


def sqrt_psd(g: torch.Tensor) -> torch.Tensor:
    w, v = torch.linalg.eigh((g + g.T) / 2)
    return (v * w.clamp_min(0).sqrt()) @ v.T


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

    def __init__(self, n: int, dtype, zero_odd: bool):
        self.cols = _Growing(n, dtype)
        self.L = torch.zeros(0, 0, dtype=dtype)
        self.parities: list = []                    # distinct parities (dicts, or None)
        self.parity_of = torch.zeros(0, dtype=torch.long)     # per column: index into parities
        self.zero_odd = zero_odd
        self._masks: dict = {}

    @property
    def size(self) -> int:
        return self.cols.size

    def _parity_index(self, parity) -> int:
        for i, p in enumerate(self.parities):
            if p == parity:
                return i
        self.parities.append(None if parity is None else dict(parity))
        self._masks = {}
        return len(self.parities) - 1

    def odd(self, parity: dict) -> torch.Tensor:
        """The columns whose product with a vector of ``parity`` is odd under a source (boolean, one per column)."""
        key = tuple(sorted(parity.items()))
        table = self._masks.get(key)
        if table is None:
            table = torch.tensor([p is not None and odd_product(p, parity) for p in self.parities], dtype=torch.bool)
            self._masks[key] = table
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
        scale = max(float(torch.diagonal(x.T @ x).max()) / x.shape[0], 1e-300)
        keep = w > tol * scale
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
    (zero for controls), ``pair_of`` per regression column the index of its (input parity, leaf parity) in ``pairs`` (-1:
    a control), and the recent inputs (exact repeats)."""

    def __init__(self, n_in: int, n_out: int, dtype):
        self.basis = _Basis(n_in, dtype, zero_odd=True)
        self.leaves = _Growing(n_out, dtype)
        self.blocks: list[tuple] = []
        self.controls = 0
        self.regression: _Basis | None = None
        self.fed: _Growing | None = None
        self.pairs: list[tuple] = []
        self.pair_of = torch.zeros(0, dtype=torch.long)
        self.included = 0                           # other family's blocks in the regression basis
        self.recent: list[tuple] = []               # (input, parity, leaf)
        self.count = 0

    def __bool__(self) -> bool:
        return self.count > 0


class GaussianMatrix:
    def __init__(self, source: str, c_in: int, c_out: int, rho: float, gen: torch.Generator, dtype=torch.float64,
                 tol: float = PINV_RTOL):
        self.source, self.c_in, self.c_out, self.rho = source, c_in, c_out, rho
        self.gen, self.dtype, self.tol = gen, dtype, tol
        self.fwd, self.bwd = _Family(c_in, c_out, dtype), _Family(c_out, c_in, dtype)

    def apply(self, x: torch.Tensor, parity: dict) -> tuple[torch.Tensor, dict]:
        """W-hat x for x (c_in, m) of the given parity: (c_out, m) and its parity."""
        return self._apply(x, parity, self.fwd, self.bwd, var=1.0, s2=1.0, n_out=self.c_out)

    def apply_t(self, y: torch.Tensor, parity: dict) -> tuple[torch.Tensor, dict]:
        """W-hat^T y for y (c_out, m)."""
        return self._apply(y, parity, self.bwd, self.fwd, var=self.rho, s2=self.rho, n_out=self.c_in)

    def _apply(self, x, parity, same: _Family, other: _Family, var: float, s2: float, n_out: int):
        """W-hat x with every column of x scaled to unit RMS first (W-hat acts linearly on each column, and the Gaussian
        conditioning is invariant to a consistent rescaling of the vectors it sees: a Z-dot term y c has y and c scaling
        inversely), the result scaled back. Orders of a series differ by many powers of ten in coefficient at low orders
        (an expansion in r^-1/2 of a quantity that is huge there), and one such column would otherwise make the Gram
        matrices of the conditioning ill-conditioned."""
        scale = x.pow(2).mean(0).sqrt()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        z, par = self._apply_unit(x / scale, parity, same, other, var, s2, n_out)
        return z * scale, par

    def _apply_unit(self, x, parity, same: _Family, other: _Family, var: float, s2: float, n_out: int):
        m = x.shape[1]
        # the exact flips of x's sources flip W-hat x too; their own-values flips (key~) do not: W-hat x is a leaf of
        # W's Gaussian family, whose law depends on its inputs only through deterministic Gram entries (provenance.source)
        leaf_par = par_mul(without_own(parity), source(self.source))
        noise = torch.randn(n_out, m, generator=self.gen, dtype=self.dtype)
        repeat = next((leaf for prev, pp, leaf in same.recent
                       if prev.shape == x.shape and pp == parity and torch.equal(prev, x)), None)
        basis = same.basis
        if repeat is not None:            # the same vector again: the same Gaussian part, exactly
            z_hat = repeat
        else:
            a = basis.whiten(basis.gram_with(x, parity))
            residual = x.T @ x / x.shape[0] - a.T @ a
            z_hat = same.leaves.value @ basis.coefficients(a) + noise @ sqrt_psd(var * residual)
        out_par = leaf_par
        z = z_hat
        if other:
            zdot, out_par = self._zdot(x, parity, same, other, leaf_par)
            if zdot is not None:
                z = z_hat + s2 * zdot
        if repeat is not None:
            return z, out_par
        start = basis.size
        added = basis.extend(x, parity, a, residual, self.tol)
        if added.shape[1]:
            same.leaves.append(z_hat @ added)
            same.blocks.append((start, added.shape[1], dict(parity), leaf_par))
        if not other:
            same.controls = basis.size
        same.count += 1
        same.recent = (same.recent + [(x, dict(parity), z_hat)])[-REPEATS:]
        return z, out_par

    def _zdot(self, x, parity, same: _Family, other: _Family, out_par: dict):
        """sum_y y E[dx / dZ-hat^{W^T y}] over the other family's inputs y (the regression of x on their Gaussian parts,
        with this family's controls), and the parity of W x with it."""
        reg = self._regression(same, other)
        live = same.pair_of >= 0
        if not bool(live.any()):
            return None, out_par
        g = reg.cols.value.T @ x / x.shape[0]
        g[reg.odd(parity)] = 0                      # the other family's leaves of odd product with x (controls: never)
        if not bool(torch.any(g[live] != 0)):
            return None, out_par
        c = reg.coefficients(reg.whiten(g))
        c[~live] = 0
        nonzero = torch.any(c != 0, dim=1)
        if not bool(nonzero.any()):
            return None, out_par
        for i in torch.unique(same.pair_of[nonzero & live]).tolist():
            fed, leaf = same.pairs[i]
            out_par = par_merge(out_par, zdot_parity(fed, parity, leaf))
        return same.fed.value @ c, out_par

    def _regression(self, same: _Family, other: _Family) -> _Basis:
        """The regression basis of ``same``'s Z-dot, brought up to date: its controls first, then the other family's leaves
        block by block, with the matching combinations of the other family's inputs (``same.fed``; zero for controls)."""
        if same.regression is None:
            reg = _Basis(same.basis.cols.value.shape[0], self.dtype, zero_odd=False)
            same.regression, same.fed = reg, _Growing(other.basis.cols.value.shape[0], self.dtype)
            if same.controls:
                v = same.basis.cols.value[:, :same.controls]
                kept = reg.extend(v, None, v.new_zeros(0, v.shape[1]), v.T @ v / v.shape[0], self.tol)
                same.fed.append(v.new_zeros(same.fed.data.shape[0], kept.shape[1]))
                same.pair_of = torch.full((kept.shape[1],), -1, dtype=torch.long)
        reg = same.regression
        while same.included < len(other.blocks):
            start, size, in_par, leaf_par = other.blocks[same.included]
            u = other.leaves.value[:, start:start + size]
            a = reg.whiten(reg.cols.value.T @ u / u.shape[0])
            kept = reg.extend(u, leaf_par, a, u.T @ u / u.shape[0] - a.T @ a, self.tol)
            k = kept.shape[1]
            if k:
                same.fed.append(other.basis.cols.value[:, start:start + size] @ kept)
                pair = next((i for i, p in enumerate(same.pairs) if p == (in_par, leaf_par)), None)
                if pair is None:
                    same.pairs.append((in_par, leaf_par))
                    pair = len(same.pairs) - 1
                same.pair_of = torch.cat([same.pair_of, torch.full((k,), pair, dtype=torch.long)])
            same.included += 1
        return reg
