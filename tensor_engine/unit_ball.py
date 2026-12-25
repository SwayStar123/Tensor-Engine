"""Norm balls on a matrix view: value, LMO (the steepest step), projection and dual norm of the three forms a use's norm
takes (`param_geometry.ParamNorm`): the operator norm, the largest l2 line along an axis, the largest entry. The one
implementation `max_norm` (steps in a max of uses' norms), `tangent` (steps on a tangent space) and `calculus` share
(claim `tangent_duality` (g)-(h))."""
from __future__ import annotations

from dataclasses import dataclass

from .errors import DerivationError
from .exponents import Mono, is_mono

BLOCKS = ("matrix", "columns", "rows", "entries")
KINDS = ("sign", "columns", "rows", "spectral")     # `ParamNorm.kind`s
RANK_TOLERANCE = 1e-12      # singular values below this share of the top one are zero in an LMO


def operator_norm(x):
    """The top singular value of the matrix ``x``, in float64: the root of its Gram matrix's top eigenvalue on the
    smaller side (exact to rounding, relative to itself), x first scaled by its largest entry where that lies outside
    [1e-100, 1e100] (the squares would leave float64's range). No host sync: it runs under vmap."""
    import torch
    x = x.double()
    peak = torch.maximum(x.max(), -x.min())
    scale = torch.where((peak >= 1e-100) & (peak <= 1e100) | (peak == 0), torch.ones_like(peak), peak)
    x = x / scale
    gram = x @ x.T if x.shape[0] <= x.shape[1] else x.T @ x
    return torch.linalg.eigvalsh(gram)[-1].clamp_min(0).sqrt() * scale


@dataclass(frozen=True)
class UnitBall:
    """{A : ||A|| <= 1}, ||A|| = max over blocks of a block's spectral norm / r: the whole matrix ("matrix"), its
    columns or rows (Euclidean norms), or its entries (absolute values); r = rows^a cols^b, ``radius`` = (a, b).
    ``uses``: in a max of uses' norms (`max_norm`), the uses (`param_geometry.ParamNorm`) whose balls a step of this
    one (the governing use's) is rescaled into (`max_norm.within_uses`)."""
    blocks: str
    radius: tuple[float, float] = (0.0, 0.0)
    uses: tuple = ()

    def __post_init__(self):
        if self.blocks not in BLOCKS:
            raise ValueError(f"unit ball blocks {self.blocks!r}: one of {BLOCKS}")

    @staticmethod
    def of(kind: str, flipped: bool) -> UnitBall:
        """The ball of a `ParamNorm` kind on its (rows, cols) view (stored (in, out) if ``flipped``): the polar factor's
        spectral ball sqrt(out / in) ("spectral"), unit-RMS columns (the out side) or rows of norm 1 / sqrt(length) (the
        in side), the sign's l-infinity ball (`calculus.Dual`, claim `dual_step`)."""
        if kind not in KINDS:
            raise ValueError(f"unit ball of norm kind {kind!r}: one of {KINDS}")
        if kind == "sign":
            return UnitBall("entries")
        if kind == "spectral":
            return UnitBall("matrix", (-0.5, 0.5) if flipped else (0.5, -0.5))
        out_side = kind == "columns"
        power = 0.5 if out_side else -0.5
        return UnitBall("columns", (power, 0.0)) if out_side != flipped else UnitBall("rows", (0.0, power))

    @property
    def axis(self) -> int | None:
        """The axis a line's entries run along (the norm of columns is over axis 0, of rows over axis 1); None if the
        blocks are not lines."""
        return {"columns": 0, "rows": 1}.get(self.blocks)

    def noise_floor(self, rows, cols, rank):
        """The exponent by which a flat rank-``rank`` mean's ratio to iid noise is larger at this ball's readout than
        entry by entry: sqrt(min(rows, cols) / rank) at the spectral ball, whose polar factor saturates where the
        signal's singular values reach the noise's, sqrt(max(rows, cols)) per unit entry variance (findings
        2026-12-25); None on line and entry balls, which read the entry ratio. ``rank`` None: not stated."""
        if self.blocks != "matrix":
            return None
        fan = rows.min(cols)
        if fan == Mono():
            return fan
        if not is_mono(fan):
            raise DerivationError(f"its ball's noise floor reads min({rows}, {cols}), which the exponents do not order")
        if rank is None:
            raise DerivationError("its ball's noise floor needs the mean gradient's rank exponent, which is not "
                                  "stated (`TrainingScale.signal_rank`)")
        floor = (fan - rank) / 2
        if any(power < 0 for _, power in floor.powers):
            raise DerivationError(f"the stated signal rank {rank} outgrows min({rows}, {cols})")
        return floor

    def scale(self, rows, cols):
        """log(1 / r) on a view of (log rows, log cols) (floats or exponents): the norm is exp(scale) times the raw
        block norm."""
        return -(rows * self.radius[0] + cols * self.radius[1])

    def r(self, rows: int, cols: int) -> float:
        """The radius rows^a cols^b on a (rows, cols) view."""
        return rows ** self.radius[0] * cols ** self.radius[1]

    def lines(self, x):
        """Each line's (vector block's) norm, kept as a broadcastable axis."""
        return x.norm(dim=self.axis, keepdim=True)

    def norm(self, x):
        """||x|| as a 0-dim tensor (the operator norm in float64, `operator_norm`)."""
        if self.blocks == "matrix":
            top = operator_norm(x)
        elif self.blocks == "entries":
            top = x.abs().max()
        else:
            top = self.lines(x).max()
        return top / self.r(*x.shape)

    def dual(self, x):
        """The dual norm r Sum |x_block|: the nuclear norm, the sum of the lines' norms or of |entries|, times r."""
        import torch

        if self.blocks == "matrix":
            total = torch.linalg.svdvals(x).sum()
        elif self.blocks == "entries":
            total = x.abs().sum()
        else:
            total = self.lines(x).sum()
        return self.r(*x.shape) * total

    def lmo(self, x, eps: float = 0.0):
        """A maximiser of <x, A> over the ball, so <x, lmo(x)> is `dual` (blocks of x that vanish contribute 0 with any
        choice: singular values below `RANK_TOLERANCE` of the top are dropped, so use `dual` for the bound; claim
        `tangent_duality`'s attainment and bounds at radius r). ``eps``: added to each line's norm, the damped step of
        a vector block; ignored for "matrix" and "entries"."""
        import torch

        r = self.r(*x.shape)
        if self.blocks == "matrix":
            u, s, vh = torch.linalg.svd(x, full_matrices=False)
            rank = int((s > s[0] * RANK_TOLERANCE).sum()) if s.numel() and s[0] > 0 else 0
            return r * (u[:, :rank] @ vh[:rank])
        if self.blocks == "entries":
            return r * torch.sign(x)
        norms = self.lines(x) + eps
        return x * (r / torch.where(norms > 0, norms, 1))

    def project(self, y):
        """The Frobenius-nearest point of the ball: each block's singular values (norm, absolute value) clipped at r."""
        import torch

        r = self.r(*y.shape)
        if self.blocks == "matrix":
            u, s, vh = torch.linalg.svd(y, full_matrices=False)
            return (u * s.clamp(max=r)) @ vh
        if self.blocks == "entries":
            return y.clamp(-r, r)
        return y * (r / self.lines(y).clamp_min(r))
