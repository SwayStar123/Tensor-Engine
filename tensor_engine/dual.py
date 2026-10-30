"""Steepest descent in each parameter's derived norm (`param_geometry.ParamNorm`): Modula's dualisation, read off the
graph. Each kind's unit-norm step is its block's scaled polar factor (claim `dual_step`): sqrt(fan_out / fan_in) U V^T
("spectral", Muon's Newton-Schulz scaled), unit-RMS columns ("columns"), rows of norm 1 / sqrt(length) ("rows"), the
sign ("sign"). The step moves its block's output by O(1) per unit lr, so the lr keeps only the engine's derived
coefficients (depth, batch, duration), in place of Modula's masses and sensitivities. Registered with `calculus`.

A parameter whose uses read it differently or in slices (a tied lookup and head, a packed bias) steps in the max of
its uses' norms (`max_norm`): every use's norm of the step is at most 1, so every use's output moves by O(1) per unit
of lr times its own multiplier. Its exponent rules are those of the use whose norm the max is along the scaling axes
(`ParamNorm.uses`): the max-norm step lies in that use's ball and is within a Θ(1) factor of its step in descent, and
that use binds (n_j <= C n_k for every use j and max_j n_j = 1 give n_k >= 1 / C: derived, not assumed); the others
may sit below 1 at scale, which the derivation's per-use desiderata (`Derivation.lazy`) judge. The derived multipliers
are not in the uses' norms: a use whose multiplier shrinks against another's moves by its multiplier per unit lr.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from . import max_norm
from .assumptions import Structure
from .calculus import (FLAT_SPECTRUM, ORTHOGONAL_INPUT_CAPTURE, ORTHOGONAL_SATURATED_BRANCH, Chain, Elementwise,
                       MemoryClass, Orthogonal, Transform, _frobenius, _linear_map, _spectral_entry)
from .claims import DUAL_STEP, ORTHOGONAL_DAMPING
from .errors import DerivationError
from .exponents import ONE, Mono
from .param_geometry import ParamGeometry, ParamNorm

KINDS = ("auto", "spectral", "columns", "rows", "sign")


@dataclass(frozen=True)
class Dual(Transform):
    """``kind`` "auto" is a descriptor: `resolved` gives each parameter its norm's kind, block fans, stored ``rows`` and
    ``flipped`` layout (an explicit kind must match the derived one) and, for a max of uses' norms, the ``uses``; only a
    resolved step executes. ``rank``, ``momentum``: as `Orthogonal`'s (Muon's defaults); ``gap``: the relative gap at
    which a max-norm solve stops (`max_norm`)."""
    kind: str = "auto"
    fan_in: Mono | None = None
    fan_out: Mono | None = None
    rows: int | None = None
    flipped: bool = False
    uses: tuple[ParamNorm, ...] = ()
    rank: str | Mono = "full"
    momentum: float = 0.95
    gap: float = 1e-6
    memory_class = MemoryClass.FIXED
    null_from_start = True      # stateless given the momentum filter
    normalises_after_filter = True
    output_homogeneity = (0, 0)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Dual kind {self.kind!r}: one of {KINDS}")
        Orthogonal(rank=self.rank)      # validates the rank

    @property
    def name(self):
        return "dual"

    @property
    def executable(self):
        return self.kind != "auto"

    @property
    def _matrix(self) -> bool:
        """A spectral block (an unresolved descriptor reads its exponents as one)."""
        return self.kind in ("auto", "spectral")

    @property
    def spectral(self):
        return self._matrix

    @property
    def _orthogonal(self) -> Orthogonal:
        return Orthogonal(rank=self.rank, momentum=self.momentum)

    @property
    def damping_homogeneity(self):
        return None if self.kind == "sign" else (1, 0)

    def below_damping_degree(self):
        return None if self.kind == "sign" else 1

    @property
    def cap(self) -> Mono | None:
        return self._orthogonal.cap if self._matrix else ONE     # a vector block has rank one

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
        norm = geometry.norm
        if norm is None or norm.kind is None:
            raise DerivationError(f"dual: no steepest-descent step for this parameter: "
                                  f"{'no derived norm' if norm is None else norm.reason}")
        if self.kind not in ("auto", norm.kind):
            raise DerivationError(f"dual {self.kind}: the parameter's norm is {norm.reason}")
        rank = self._orthogonal.resolved(geometry).rank
        return dataclasses.replace(self, kind=norm.kind, fan_in=norm.fan_in, fan_out=norm.fan_out, rows=norm.rows,
                                   flipped=norm.flipped, uses=norm.uses, rank=rank)

    def stored_rows(self, param, transposed: bool = False) -> int:
        if self.rows is None:
            return super().stored_rows(param, transposed)
        return len(param.shape) - self.rows if transposed else self.rows     # stored (in, out): the other run

    def transposed(self) -> Transform:
        return dataclasses.replace(self, flipped=not self.flipped,
                                   uses=tuple(dataclasses.replace(use, flipped=not use.flipped) for use in self.uses))

    def _of(self, use) -> Dual:
        """The step in one use's norm alone."""
        return dataclasses.replace(self, kind=use.kind, flipped=use.flipped, uses=())

    def _block(self, fi: Mono, fo: Mono) -> tuple[Mono, Mono]:
        """One block's fans: the norm's, or (unresolved) the fans the rule is given."""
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
        self._executed()
        import torch

        if "m" not in state:
            state["m"] = torch.zeros_like(g)
        state["m"].mul_(self.momentum).add_(g)
        return self.direction(g + self.momentum * state["m"], eps)

    def direction(self, u, eps: float = 1e-7):
        """The unit-norm step of the momentum-filtered gradient ``u`` (stateless). In a max of uses' norms: closed form
        where one use's norm is the max at these sizes (that use's step, as exact as its own), else a certified solve,
        exactly in every use's ball, damped by eps as the governing use's own step is (`_damping`)."""
        import torch

        from .newton_schulz import orthogonalise
        if self.uses:
            return max_norm.step(self.uses, u, lambda use, g: self._of(use).direction(g, eps),
                                 lambda g: self._damping(g, eps), self.gap)
        rows, cols = u.shape
        if self.kind == "sign":
            return torch.sign(u)
        if self.kind == "spectral":
            return orthogonalise(u, eps=eps) * ((cols / rows) if self.flipped else (rows / cols)) ** 0.5
        # one vector per column (axis 0) or row; sqrt(length) u / |u| for the block's out side, u / (sqrt(length) |u|)
        # for its in side
        out_side = self.kind == "columns"
        axis = 0 if out_side != self.flipped else 1
        length = u.shape[axis]
        scale = length ** 0.5 if out_side else length ** -0.5
        return u * (scale / (u.norm(dim=axis, keepdim=True) + eps))

    def _damping(self, g, eps: float) -> float:
        """m / (m + eps), m the largest block's ||g||_F in the governing use's layout (as its own step is damped: degree
        one below eps, `damping_homogeneity`); 1 for the undamped sign."""
        shape = max_norm.atom(self, 0.0, 0.0)
        if shape.form == "entry":
            return 1.0
        m = (g.norm() if shape.form == "op" else g.norm(dim=shape.axis).max()).item()
        return m / (m + eps)

    def momentum_filter(self, betas):
        return self._orthogonal.momentum_filter(betas)

    def correlation_map(self, rows, cols):
        self._executed()
        if self.uses:
            leads = [lead for *_, lead in max_norm.plan(self.uses, rows, cols)]
            if None in leads or len({lead.kind for lead in leads}) > 1:
                raise NotImplementedError(
                    f"dual: at {rows} x {cols} no single kind of use norm is the max of its uses' norms on every part, "
                    "so the step is a convex solve, whose pure-noise correlation map is neither stated nor measured")
            return self._of(leads[0]).correlation_map(rows, cols)
        if self.kind == "sign":
            return Elementwise(damped=False).correlation_map(rows, cols)      # the sign's arcsine law, exact
        if self.kind == "spectral":
            return self._orthogonal.correlation_map(rows, cols)
        # normalised Gaussian vectors keep their correlation up to O(1 / length): the sampler measures the rest
        return _linear_map(rows, cols)

    def null_map_sampler(self):
        """The step's stateless form, measured per shape by the confinement null where the map above is approximate
        (its default eps negligible against pure-noise vector norms, as for Muon's); a max of uses' norms always (its
        closed form at a shape, which `correlation_map` checks exists)."""
        return None if self.kind == "sign" and not self.uses else self.direction


DUAL = Chain(Dual(), "dual")
