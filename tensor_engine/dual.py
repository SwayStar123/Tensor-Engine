"""Steepest descent in each parameter's derived norm: Modula's dualisation, read off the graph.

`Dual` is one optimizer transform whose step is the unit-norm direction of steepest descent in the parameter's norm
(`param_geometry.ParamNorm`, derived from how its uses apply it: `Primitive.param_roles`), after Nesterov momentum:

* "spectral" (an RMS→RMS operator): sqrt(fan_out / fan_in) U V^T, Muon's orthogonalisation (`newton_schulz`) scaled;
* "columns" (an added vector, a lookup's columns): every column scaled to unit RMS;
* "rows" (a vector summed against an RMS input): every row scaled to norm 1 / sqrt(its length);
* "sign" (an entrywise multiplier): the sign.

Each is the scaled polar factor of its block (claim `dual_step`), so the exponents are one formula: entries
`spectral_entry_scale` with singular values `dual_step`'s. The step moves its block's output by O(1) per unit lr
whatever the widths, so what is left for the learning rate is the engine's derived coefficient (depth, batch, duration,
the stated alignment), in place of Modula's masses and sensitivities. Imported by `calculus` (which the transform
registers with); torch-free (torch is imported by `execute`).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .assumptions import Structure
from .calculus import (FLAT_SPECTRUM, ORTHOGONAL_INPUT_CAPTURE, ORTHOGONAL_SATURATED_BRANCH, Chain, MemoryClass,
                       Transform, _frobenius, _spectral_entry)
from .claims import DUAL_STEP, ORTHOGONAL_DAMPING
from .errors import DerivationError
from .exponents import ONE, Mono
from .param_geometry import ParamGeometry

KINDS = ("auto", "spectral", "columns", "rows", "sign")


@dataclass(frozen=True)
class Dual(Transform):
    """Steepest descent in the parameter's `ParamNorm` (module docstring). ``kind`` "auto" (the default) is read off
    each parameter by `resolved`, with its block's fans (``fan_in`` / ``fan_out``), the stored rows of the executed
    view (``rows``, `Transform.stored_rows`) and whether the view holds the block flipped (``flipped``,
    `ParamNorm.flipped`; `transposed` toggles it for a matrix stored transposed); a bare "auto" (no parameter) reads its
    (rows, cols) matrix as one RMS→RMS block. ``rank``: R of a spectral block's gradient, as for `Orthogonal`
    ("auto": the parameter's hard uses, `ParamGeometry.uses`). ``momentum``: Nesterov's, as Muon's. A parameter whose
    norm has no closed-form dual (`ParamNorm.kind` None) is refused."""
    kind: str = "auto"
    fan_in: Mono | None = None
    fan_out: Mono | None = None
    rows: int | None = None
    flipped: bool = False
    rank: str | Mono = "auto"
    momentum: float = 0.95
    memory_class = MemoryClass.FIXED
    executable = True
    null_from_start = True      # stateless given the momentum filter
    normalises_after_filter = True
    output_homogeneity = (0, 0)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Dual kind {self.kind!r}: one of {KINDS}")
        if isinstance(self.rank, Mono):
            if not ONE.le(self.rank):
                raise ValueError(f"Dual rank {self.rank}: a rank cannot shrink along an axis (exponents >= 0)")
        elif self.rank not in ("full", "one", "auto"):
            raise ValueError(f"Dual rank {self.rank!r}: 'full', 'one', 'auto' or a Mono")

    @property
    def name(self):
        return "dual"

    @classmethod
    def variants(cls):
        return (cls(),)

    @property
    def _matrix(self) -> bool:
        return self.kind in ("auto", "spectral")

    @property
    def spectral(self):
        return self._matrix

    @property
    def damping_homogeneity(self):
        return None if self.kind == "sign" else (1, 0)

    def below_damping_degree(self):
        return None if self.kind == "sign" else 1

    @property
    def cap(self) -> Mono | None:
        """A spectral block's R as an exponent (as `Orthogonal.cap`); a vector block has rank one."""
        if not self._matrix:
            return ONE
        return None if self.rank in ("full", "auto") else ONE if self.rank == "one" else self.rank

    @property
    def structure(self):
        if self.kind == "sign":
            return Structure.SIGN
        return Structure.ALIGNED if self.cap == ONE else Structure.FLAT

    @property
    def assumes(self):
        if not self._matrix:
            return ()
        common = (ORTHOGONAL_SATURATED_BRANCH, ORTHOGONAL_INPUT_CAPTURE)
        return common if self.rank == "one" else (FLAT_SPECTRUM, *common)

    def resolved(self, geometry: ParamGeometry) -> Transform:
        if self.kind != "auto":
            return self
        norm = geometry.norm
        if norm is None or norm.kind is None:
            raise DerivationError(f"dual: no steepest-descent step for this parameter: "
                                  f"{'no derived norm' if norm is None else norm.reason}")
        uses = ONE.max(geometry.uses)          # a rank is at least 1
        rank = self.rank if self.rank != "auto" else "one" if uses == ONE else uses
        return dataclasses.replace(self, kind=norm.kind, fan_in=norm.fan_in, fan_out=norm.fan_out, rows=norm.rows,
                                   flipped=norm.flipped, rank=rank)

    def stored_rows(self, param) -> int:
        return len(param.out_dims) if self.rows is None else self.rows

    def transposed(self) -> Transform:
        return dataclasses.replace(self, flipped=not self.flipped)

    def _block(self, fi: Mono, fo: Mono) -> tuple[Mono, Mono]:
        """One block's fans: the norm's, or (bare) the fans the rule is given."""
        return (fi, fo) if self.fan_in is None else (self.fan_in, self.fan_out)

    def entry(self, g, fi, fo):
        fi, fo = self._block(fi, fo)
        (sing,) = DUAL_STEP.exponent(fan_in=fi, fan_out=fo)
        rank = fi.min(fo) if self.cap is None else fi.min(fo).min(self.cap)
        return _spectral_entry(sing, rank, fi, fo)

    def eps(self, g, fi, fo):
        if self.kind == "sign":
            return None
        (out,) = ORTHOGONAL_DAMPING.exponent(frob=_frobenius(g, *self._block(fi, fo)))
        return out

    def vectors(self):
        return self

    def execute(self, g, state, t, betas, eps):
        import torch

        from .newton_schulz import orthogonalise
        if "m" not in state:
            state["m"] = torch.zeros_like(g)
        state["m"].mul_(self.momentum).add_(g)
        u = g + self.momentum * state["m"]
        rows, cols = u.shape
        if self.kind == "sign":
            return torch.sign(u)
        if self._matrix:
            return orthogonalise(u, eps=eps) * ((cols / rows) if self.flipped else (rows / cols)) ** 0.5
        # each vector runs along the view's axis 0 (a column) unless flipped for columns, or not flipped for rows; its
        # unit-norm step is sqrt(length) u / |u| (a column of the block's out side) or u / (sqrt(length) |u|) (a row)
        out_side = self.kind == "columns"
        axis = 0 if out_side != self.flipped else 1
        length = u.shape[axis]
        scale = length ** 0.5 if out_side else length ** -0.5
        return u * (scale / (u.norm(dim=axis, keepdim=True) + eps))

    def momentum_filter(self, betas):
        mu = self.momentum
        return 1 + mu, mu, mu            # Nesterov on the gradient sequence

    def correlation_map(self, rows, cols):
        if not self._matrix:
            raise NotImplementedError(f"transform {self}: the pure-noise correlation map of a {self.kind} block")
        from .newton_schulz import correlation_map
        return correlation_map(rows, cols)


DUAL = Chain(Dual(), "dual")
