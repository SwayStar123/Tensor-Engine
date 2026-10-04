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

Arrays are (coordinates, columns): coordinates are the particles of a space (a virtual width), columns
the vectors applied at once (batch x positions).
"""
from __future__ import annotations

import torch

from .series import odd_product, par_merge, par_mul, source, without_own, zdot_parity

PINV_RTOL = 1e-9


def pinv_psd(g: torch.Tensor) -> torch.Tensor:
    w, v = torch.linalg.eigh((g + g.T) / 2)
    keep = w > PINV_RTOL * max(float(w.max()), 1e-300)
    inv = torch.where(keep, 1 / torch.where(keep, w, torch.ones_like(w)), torch.zeros_like(w))
    return (v * inv) @ v.T


def sqrt_psd(g: torch.Tensor) -> torch.Tensor:
    w, v = torch.linalg.eigh((g + g.T) / 2)
    return (v * w.clamp_min(0).sqrt()) @ v.T


class _Family:
    """The products with one of W, W^T so far: inputs, their Gaussian parts (leaves), parities."""

    def __init__(self):
        self.inputs: list[torch.Tensor] = []
        self.leaves: list[torch.Tensor] = []
        self.in_par: list[dict] = []
        self.leaf_par: list[dict] = []

    def __bool__(self) -> bool:
        return bool(self.inputs)

    def blocks(self) -> list[int]:
        return [x.shape[1] for x in self.inputs]


def _zero_odd_blocks(g: torch.Tensor, row_par: list[dict], row_sizes: list[int], col_par: list[dict],
                     col_sizes: list[int]) -> torch.Tensor:
    """Set moments between blocks whose product is odd under a source to exactly zero."""
    g = g.clone()
    r0 = 0
    for pr, nr in zip(row_par, row_sizes):
        c0 = 0
        for pc, nc in zip(col_par, col_sizes):
            if odd_product(pr, pc):
                g[r0:r0 + nr, c0:c0 + nc] = 0
            c0 += nc
        r0 += nr
    return g


class GaussianMatrix:
    def __init__(self, source: str, c_in: int, c_out: int, rho: float, gen: torch.Generator, dtype=torch.float64):
        self.source, self.c_in, self.c_out, self.rho = source, c_in, c_out, rho
        self.gen, self.dtype = gen, dtype
        self.fwd, self.bwd = _Family(), _Family()
        self.controls = {id(self.fwd): 0, id(self.bwd): 0}   # inputs recorded before the other family's first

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
        n_in = x.shape[0]
        # the exact flips of x's sources flip W-hat x too; their own-values flips (key~) do not: W-hat x is a leaf of
        # W's Gaussian family, whose law depends on its inputs only through deterministic Gram entries (provenance.source)
        leaf_par = par_mul(without_own(parity), source(self.source))
        noise = torch.randn(n_out, m, generator=self.gen, dtype=self.dtype)
        g_nn = x.T @ x / n_in
        repeat = next((i for i, (prev, pp) in enumerate(zip(same.inputs, same.in_par))
                       if prev.shape == x.shape and pp == parity and torch.equal(prev, x)), None)
        if repeat is not None:            # the same vector again: the same Gaussian part, exactly
            z_hat = same.leaves[repeat]
        elif same:
            p = torch.cat(same.inputs, 1)
            leaves = torch.cat(same.leaves, 1)
            g_pp = _zero_odd_blocks(p.T @ p / n_in, same.in_par, same.blocks(), same.in_par, same.blocks())
            g_pn = _zero_odd_blocks(p.T @ x / n_in, same.in_par, same.blocks(), [parity], [m])
            beta = pinv_psd(g_pp) @ g_pn
            cond = var * (g_nn - g_pn.T @ beta)
            z_hat = leaves @ beta + noise @ sqrt_psd(cond)
        else:
            z_hat = noise @ sqrt_psd(var * g_nn)
        out_par = leaf_par
        z = z_hat
        if other:
            y = torch.cat(other.inputs, 1)        # vectors fed to the transposed matrix (they live in our output space)
            u = torch.cat(other.leaves, 1)        # their Gaussian parts (in our input space)
            e = _zero_odd_blocks(u.T @ x / n_in, other.leaf_par, other.blocks(), [parity], [m])
            if bool(torch.any(e != 0)):
                k_u = u.shape[1]
                n_cv = self.controls[id(same)]
                if n_cv:
                    v = torch.cat(same.inputs[:n_cv], 1)
                    z_all = torch.cat([u, v], 1)
                    e = torch.cat([e, v.T @ x / n_in], 0)
                else:
                    z_all = u
                c = (pinv_psd(z_all.T @ z_all / n_in) @ e)[:k_u]
                z = z_hat + s2 * (y @ c)
                k0 = 0
                for py, pu, k in zip(other.in_par, other.leaf_par, other.blocks()):
                    if bool(torch.any(c[k0:k0 + k] != 0)):          # the fed vectors times a coefficient E[u x]
                        out_par = par_merge(out_par, zdot_parity(py, parity, pu))
                    k0 += k
        if repeat is not None:
            return z, out_par
        if not other:
            self.controls[id(same)] = len(same.inputs) + 1
        same.inputs.append(x)
        same.leaves.append(z_hat)
        same.in_par.append(dict(parity))
        same.leaf_par.append(leaf_par)
        return z, out_par
